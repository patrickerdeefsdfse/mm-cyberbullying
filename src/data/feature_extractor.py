"""
离线多模态特征提取器
核心策略: 逐个加载预训练模型 → 提取特征 → 保存 → 释放显存
每个模型峰值显存 ~2GB, RTX 4060 8GB 完全够用
"""
import os
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm


class MultiModalFeatureExtractor:
    """
    多模态特征提取器
    参照 MM-HSD (ACM MM 2025) 的验证配方:
    - 视觉: ViT-base-patch16-224
    - 音频: wav2vec2-base
    - 文本/OCR: Detoxify (toxic-bert)
    """

    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.feat_config = config["feature_extraction"]

    # ===================== 视觉特征 =====================

    def extract_visual_features(self, frames_list: List[np.ndarray],
                                video_ids: List[str], save_dir: str):
        """
        使用冻结的 ViT-base 提取帧级视觉特征
        Args:
            frames_list: list of np.ndarray, each (num_frames, H, W, 3)
            video_ids: 视频ID列表
            save_dir: 特征保存目录
        """
        from transformers import ViTModel, ViTImageProcessor

        os.makedirs(save_dir, exist_ok=True)
        model_name = self.feat_config["visual"]["model_name"]
        batch_size = self.feat_config["visual"]["batch_size"]

        print(f"\n[Visual] Loading {model_name}...")
        processor = ViTImageProcessor.from_pretrained(model_name)
        model = ViTModel.from_pretrained(model_name).to(self.device)
        model.eval()
        print(f"[Visual] Model loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

        for vid_id, frames in tqdm(zip(video_ids, frames_list), total=len(video_ids),
                                    desc="[Visual] Extracting"):
            save_path = os.path.join(save_dir, f"{vid_id}_visual.pt")
            if os.path.exists(save_path):
                continue

            frame_features = []
            # 分批处理帧
            for i in range(0, len(frames), batch_size):
                batch_frames = frames[i:i + batch_size]
                inputs = processor(images=list(batch_frames), return_tensors="pt").to(self.device)

                with torch.no_grad():
                    outputs = model(**inputs)
                    # 使用 [CLS] token 作为帧特征
                    cls_features = outputs.last_hidden_state[:, 0, :]  # (batch, 768)
                    frame_features.append(cls_features.cpu())

            # (num_frames, 768)
            all_features = torch.cat(frame_features, dim=0)
            torch.save(all_features, save_path)

        # 释放显存
        del model, processor
        torch.cuda.empty_cache()
        print("[Visual] Features extracted and model unloaded.")

    # ===================== 音频特征 =====================

    def extract_audio_features(self, audio_paths: List[Optional[str]],
                                video_ids: List[str], save_dir: str):
        """
        使用冻结的 wav2vec2-base 提取音频特征
        """
        from transformers import Wav2Vec2Model, Wav2Vec2Processor
        import librosa

        os.makedirs(save_dir, exist_ok=True)
        model_name = self.feat_config["audio"]["model_name"]
        sr = self.config["preprocessing"]["sample_rate"]
        max_len = self.config["preprocessing"]["max_audio_length"]

        print(f"\n[Audio] Loading {model_name}...")
        processor = Wav2Vec2Processor.from_pretrained(model_name)
        model = Wav2Vec2Model.from_pretrained(model_name).to(self.device)
        model.eval()
        print(f"[Audio] Model loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

        for vid_id, audio_path in tqdm(zip(video_ids, audio_paths), total=len(video_ids),
                                        desc="[Audio] Extracting"):
            save_path = os.path.join(save_dir, f"{vid_id}_audio.pt")
            if os.path.exists(save_path):
                continue

            if audio_path is None or not os.path.exists(audio_path):
                # 无音频时用零向量
                feat = torch.zeros(1, self.feat_config["audio"]["feature_dim"])
                torch.save(feat, save_path)
                continue

            try:
                waveform, _ = librosa.load(audio_path, sr=sr, mono=True, duration=max_len)
                inputs = processor(waveform, sampling_rate=sr, return_tensors="pt",
                                   padding=True, truncation=True, max_length=sr * max_len)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = model(**inputs)
                    # 对时间维度平均池化 → (1, 768)
                    hidden = outputs.last_hidden_state  # (1, T, 768)
                    feat = hidden.mean(dim=1).cpu()      # (1, 768)

                torch.save(feat, save_path)
            except Exception as e:
                print(f"[Warning] Audio extraction failed for {vid_id}: {e}")
                feat = torch.zeros(1, self.feat_config["audio"]["feature_dim"])
                torch.save(feat, save_path)

        del model, processor
        torch.cuda.empty_cache()
        print("[Audio] Features extracted and model unloaded.")

    # ===================== 文本特征 =====================

    def extract_text_features(self, texts: List[str], video_ids: List[str],
                               save_dir: str, suffix: str = "text"):
        """
        使用冻结的 Detoxify (toxic-bert) 提取文本特征
        同时用于 ASR转录文本 和 OCR屏幕文字
        """
        from transformers import AutoTokenizer, AutoModel

        os.makedirs(save_dir, exist_ok=True)
        model_name = self.feat_config["text"]["model_name"]
        max_length = self.config["preprocessing"]["max_text_length"]
        batch_size = self.feat_config["text"]["batch_size"]

        print(f"\n[Text-{suffix}] Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(self.device)
        model.eval()
        print(f"[Text-{suffix}] Model loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

        for i in tqdm(range(0, len(texts), batch_size),
                      desc=f"[Text-{suffix}] Extracting"):
            batch_texts = texts[i:i + batch_size]
            batch_ids = video_ids[i:i + batch_size]

            # 空文本处理
            processed_texts = [t if t and len(t.strip()) > 0 else "empty" for t in batch_texts]

            inputs = tokenizer(processed_texts, return_tensors="pt", padding=True,
                               truncation=True, max_length=max_length).to(self.device)

            with torch.no_grad():
                outputs = model(**inputs)
                # 使用 [CLS] token
                cls_features = outputs.last_hidden_state[:, 0, :].cpu()  # (batch, 768)

            for j, vid_id in enumerate(batch_ids):
                save_path = os.path.join(save_dir, f"{vid_id}_{suffix}.pt")
                if not os.path.exists(save_path):
                    torch.save(cls_features[j].unsqueeze(0), save_path)  # (1, 768)

        del model, tokenizer
        torch.cuda.empty_cache()
        print(f"[Text-{suffix}] Features extracted and model unloaded.")

    # ===================== 片段级特征 =====================

    def extract_segment_features(self, segment_frames_list: List[List[np.ndarray]],
                                  video_ids: List[str], save_dir: str):
        """
        对每个视频的每个片段提取视觉特征
        用于 MultiHateGNN 风格的片段级时序建模
        输出: (num_segments, 768) per video
        """
        from transformers import ViTModel, ViTImageProcessor

        os.makedirs(save_dir, exist_ok=True)
        model_name = self.feat_config["visual"]["model_name"]

        print(f"\n[Segment] Loading {model_name}...")
        processor = ViTImageProcessor.from_pretrained(model_name)
        model = ViTModel.from_pretrained(model_name).to(self.device)
        model.eval()

        for vid_id, seg_frames in tqdm(zip(video_ids, segment_frames_list),
                                        total=len(video_ids), desc="[Segment] Extracting"):
            save_path = os.path.join(save_dir, f"{vid_id}_segment.pt")
            if os.path.exists(save_path):
                continue

            inputs = processor(images=seg_frames, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = model(**inputs)
                seg_features = outputs.last_hidden_state[:, 0, :].cpu()  # (num_segments, 768)

            torch.save(seg_features, save_path)

        del model, processor
        torch.cuda.empty_cache()
        print("[Segment] Features extracted and model unloaded.")

    # ===================== 主入口 =====================

    def extract_all(self, video_data: List[Dict], save_root: str):
        """
        对所有视频执行全模态特征提取

        Args:
            video_data: list of dicts, each with keys:
                - video_id: str
                - frames: np.ndarray (num_frames, H, W, 3)
                - segment_frames: list of np.ndarray
                - audio_path: str or None
                - transcript: str
                - ocr_text: str
            save_root: 特征保存根目录
        """
        video_ids = [d["video_id"] for d in video_data]

        # 1. 视觉特征 (帧级)
        visual_dir = os.path.join(save_root, "visual")
        self.extract_visual_features(
            [d["frames"] for d in video_data], video_ids, visual_dir
        )

        # 2. 片段级视觉特征
        segment_dir = os.path.join(save_root, "segment")
        self.extract_segment_features(
            [d["segment_frames"] for d in video_data], video_ids, segment_dir
        )

        # 3. 音频特征
        audio_dir = os.path.join(save_root, "audio")
        self.extract_audio_features(
            [d["audio_path"] for d in video_data], video_ids, audio_dir
        )

        # 4. 转录文本特征
        text_dir = os.path.join(save_root, "text")
        self.extract_text_features(
            [d["transcript"] for d in video_data], video_ids, text_dir, suffix="text"
        )

        # 5. OCR文本特征
        ocr_dir = os.path.join(save_root, "ocr")
        self.extract_text_features(
            [d["ocr_text"] for d in video_data], video_ids, ocr_dir, suffix="ocr"
        )

        print(f"\n[Done] All features saved to: {save_root}")
