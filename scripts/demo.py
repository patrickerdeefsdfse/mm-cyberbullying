"""
Gradio Demo - 交互式多模态有害内容检测
用法: python scripts/demo.py --checkpoint outputs/checkpoints/full_fold0.pt
"""
import gc
import os
import sys
import argparse
import tempfile
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.utils import load_config, get_device, get_checkpoint_path
from src.data.preprocessing import VideoPreprocessor
from src.models import build_model


class VideoAnalyzer:
    """视频分析器: 从原始视频到最终预测"""

    def __init__(self, config_path: str, checkpoint_path: str = None,
                 phase: str = "full", fold: int = 0,
                 cache_backbones: bool = False):
        self.config = load_config(config_path)
        self.device = get_device(self.config["device"]["gpu_id"])
        self.cache_backbones = cache_backbones

        # 预处理器
        self.preprocessor = VideoPreprocessor(self.config)

        # 模型
        self.model = build_model(self.config, phase=phase)
        checkpoint_path = checkpoint_path or get_checkpoint_path(
            self.config["paths"]["checkpoint_dir"], phase, fold
        )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()

        # 特征提取器 (按需加载)
        self._vit = None
        self._vit_processor = None
        self._text_model = None
        self._text_tokenizer = None
        self._wav2vec = None
        self._wav2vec_processor = None

        self.label_names = list(self.config["dataset"]["label_map"].keys())

    def _load_vit(self):
        if self._vit is None:
            from transformers import ViTModel, ViTImageProcessor
            name = self.config["feature_extraction"]["visual"]["model_name"]
            self._vit_processor = ViTImageProcessor.from_pretrained(name)
            self._vit = ViTModel.from_pretrained(name).to(self.device).eval()

    def _load_text(self):
        if self._text_model is None:
            from transformers import AutoTokenizer, AutoModel
            name = self.config["feature_extraction"]["text"]["model_name"]
            self._text_tokenizer = AutoTokenizer.from_pretrained(name)
            self._text_model = AutoModel.from_pretrained(name).to(self.device).eval()

    def _load_wav2vec(self):
        if self._wav2vec is None:
            from transformers import Wav2Vec2Model, Wav2Vec2Processor
            name = self.config["feature_extraction"]["audio"]["model_name"]
            self._wav2vec_processor = Wav2Vec2Processor.from_pretrained(name)
            self._wav2vec = Wav2Vec2Model.from_pretrained(name).to(self.device).eval()

    def _clear_backbone(self, *names: str):
        for name in names:
            setattr(self, name, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _unload_vit(self):
        self._clear_backbone("_vit", "_vit_processor")

    def _unload_text(self):
        self._clear_backbone("_text_model", "_text_tokenizer")

    def _unload_wav2vec(self):
        self._clear_backbone("_wav2vec", "_wav2vec_processor")

    def _extract_audio_feature(self, audio_path: str) -> torch.Tensor:
        if audio_path is None or not os.path.exists(audio_path):
            return torch.zeros(768, device=self.device)

        import librosa

        self._load_wav2vec()
        sr = self.config["preprocessing"]["sample_rate"]
        max_len = self.config["preprocessing"]["max_audio_length"]
        waveform, _ = librosa.load(audio_path, sr=sr, mono=True, duration=max_len)
        if waveform.size == 0:
            return torch.zeros(768, device=self.device)

        inputs = self._wav2vec_processor(
            waveform, sampling_rate=sr, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            hidden = self._wav2vec(**inputs).last_hidden_state
            feat = hidden.mean(dim=1).squeeze(0)

        if not self.cache_backbones:
            self._unload_wav2vec()

        return feat

    def _extract_features(self, video_path: str) -> dict:
        """从视频提取所有特征"""
        # 帧
        frames = self.preprocessor.extract_frames(video_path)
        segment_frames = self.preprocessor.extract_segment_frames(video_path)

        # 音频 + ASR
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = self.preprocessor.extract_audio(video_path, tmpdir)
            transcript = self.preprocessor.transcribe(audio_path)
            audio_feat = self._extract_audio_feature(audio_path)
        if not self.cache_backbones:
            self.preprocessor.unload_whisper()

        # OCR
        ocr_text = self.preprocessor.extract_ocr_text(frames)

        # 视觉特征
        self._load_vit()
        inputs = self._vit_processor(images=list(frames), return_tensors="pt").to(self.device)
        with torch.no_grad():
            visual_feat = self._vit(**inputs).last_hidden_state[:, 0, :].mean(0)

        # 片段特征
        seg_inputs = self._vit_processor(images=segment_frames, return_tensors="pt").to(self.device)
        with torch.no_grad():
            seg_feat = self._vit(**seg_inputs).last_hidden_state[:, 0, :]
        if not self.cache_backbones:
            self._unload_vit()

        # 文本特征
        self._load_text()
        for text, suffix in [(transcript, "text"), (ocr_text, "ocr")]:
            t = text if text else "empty"
            tok = self._text_tokenizer(t, return_tensors="pt", truncation=True,
                                        max_length=512).to(self.device)
            with torch.no_grad():
                feat = self._text_model(**tok).last_hidden_state[:, 0, :].squeeze(0)
            if suffix == "text":
                text_feat = feat
            else:
                ocr_feat = feat
        if not self.cache_backbones:
            self._unload_text()

        return {
            "visual": visual_feat.unsqueeze(0),
            "audio": audio_feat.unsqueeze(0),
            "text": text_feat.unsqueeze(0),
            "ocr": ocr_feat.unsqueeze(0),
            "segments": seg_feat.unsqueeze(0),
            "label": torch.tensor([0]),
            "transcript": transcript,
            "ocr_text": ocr_text,
        }

    def analyze(self, video_path: str) -> dict:
        """分析单个视频"""
        if video_path is None:
            return {"error": "No video uploaded"}

        features = self._extract_features(video_path)
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in features.items()}

        with torch.no_grad():
            outputs = self.model(batch)

        probs = torch.softmax(outputs["logits"], dim=-1).cpu().numpy()[0]
        pred = probs.argmax()

        result = {
            "prediction": self.label_names[pred],
            "confidence": float(probs[pred]),
            "probabilities": {name: float(p) for name, p in zip(self.label_names, probs)},
            "transcript": features["transcript"],
            "ocr_text": features["ocr_text"],
        }

        if "importance_weights" in outputs:
            weights = outputs["importance_weights"].cpu().numpy()[0]
            result["segment_importance"] = weights.tolist()

        return result


def create_demo(analyzer: VideoAnalyzer):
    """创建 Gradio 界面"""
    import gradio as gr

    def process_video(video):
        if video is None:
            return "请上传视频", "", ""
        result = analyzer.analyze(video)
        if "error" in result:
            return result["error"], "", ""

        # 格式化输出
        pred_text = f"**预测结果: {result['prediction']}** (置信度: {result['confidence']:.2%})\n\n"
        pred_text += "**各类别概率:**\n"
        for name, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            pred_text += f"  {name}: {prob:.4f} {bar}\n"

        if "segment_importance" in result:
            pred_text += "\n**片段重要性:**\n"
            for i, w in enumerate(result["segment_importance"]):
                bar = "█" * int(w * 50)
                pred_text += f"  片段{i}: {w:.4f} {bar}\n"

        return pred_text, result.get("transcript", ""), result.get("ocr_text", "")

    demo = gr.Interface(
        fn=process_video,
        inputs=gr.Video(label="上传视频"),
        outputs=[
            gr.Textbox(label="检测结果", lines=15),
            gr.Textbox(label="语音转写 (ASR)", lines=3),
            gr.Textbox(label="屏幕文字 (OCR)", lines=3),
        ],
        title="🛡️ 多模态网络霸凌/有害内容检测系统",
        description="上传一段视频，系统将自动分析视频帧、音频、语音转录和屏幕文字，判断内容是否包含有害/仇恨信息。",
        allow_flagging="never",
    )
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--phase", default="full")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--cache-backbones", action="store_true",
                        help="缓存特征提取编码器以降低单次延迟，但会占用更多显存")
    args = parser.parse_args()

    analyzer = VideoAnalyzer(
        args.config, args.checkpoint, args.phase,
        fold=args.fold, cache_backbones=args.cache_backbones,
    )
    demo = create_demo(analyzer)
    demo.launch(server_port=args.port, share=False)


if __name__ == "__main__":
    main()
