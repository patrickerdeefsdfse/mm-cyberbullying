"""
离线特征提取入口脚本
用法: python scripts/extract_features.py --config config/default.yaml --dataset hatemm

每个模型单独加载, 峰值显存 ~2GB, RTX 4060 8GB 安全运行
"""
import os
import sys
import argparse
import pandas as pd
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, set_seed, get_device, ensure_dir
from src.data.preprocessing import VideoPreprocessor
from src.data.feature_extractor import MultiModalFeatureExtractor


def main():
    parser = argparse.ArgumentParser(description="离线多模态特征提取")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--dataset", type=str, default="hatemm",
                        choices=["hatemm", "implihate", "dehate"])
    parser.add_argument("--skip-asr", action="store_true", help="跳过ASR转写(如果已有)")
    parser.add_argument("--skip-ocr", action="store_true", help="跳过OCR提取(如果已有)")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["dataset"]["seed"])
    device = get_device(config["device"]["gpu_id"])

    # 确定数据路径
    data_dir = os.path.join(config["paths"]["raw_dir"], args.dataset)
    video_dir = os.path.join(data_dir, "videos")
    annotation_file = os.path.join(data_dir, "annotations.csv")

    # 输出路径
    features_dir = os.path.join(config["paths"]["features_dir"], args.dataset)
    audio_dir = os.path.join(data_dir, "audio")
    ensure_dir(features_dir)
    ensure_dir(audio_dir)

    print(f"\n{'='*60}")
    print(f"Feature Extraction: {args.dataset}")
    print(f"Video dir: {video_dir}")
    print(f"Output dir: {features_dir}")
    print(f"{'='*60}")

    # 检查视频目录
    if not os.path.exists(video_dir):
        print(f"\n[ERROR] Video directory not found: {video_dir}")
        print(f"Please download the dataset and place videos in: {video_dir}")
        print(f"And create annotations.csv in: {data_dir}")
        print(f"\nExpected annotations.csv format:")
        print(f"  video_id,label")
        print(f"  video_001,0")
        print(f"  video_002,1")
        print(f"\nFor HateMM, download from: https://zenodo.org/records/7799167")
        return

    # 加载标注
    if os.path.exists(annotation_file):
        df = pd.read_csv(annotation_file)
        print(f"Loaded {len(df)} annotations from {annotation_file}")
    else:
        # 自动扫描视频文件，但不生成伪标签，避免污染后续训练
        print(f"[Warning] No annotation file found. Scanning video directory...")
        video_files = sorted([
            f for f in os.listdir(video_dir)
            if f.endswith(('.mp4', '.avi', '.mkv', '.webm', '.mov'))
        ])
        df = pd.DataFrame({
            "video_id": [Path(f).stem for f in video_files],
        })
        print(f"Prepared {len(video_files)} video IDs for feature extraction.")
        print(f"[!] Training will still require a real annotations.csv in: {data_dir}")

    video_ids = df.iloc[:, 0].astype(str).tolist()

    # 查找视频文件
    video_extensions = ['.mp4', '.avi', '.mkv', '.webm', '.mov']
    video_paths = []
    for vid_id in video_ids:
        found = False
        for ext in video_extensions:
            path = os.path.join(video_dir, f"{vid_id}{ext}")
            if os.path.exists(path):
                video_paths.append(path)
                found = True
                break
        if not found:
            # 尝试不加扩展名
            candidates = [f for f in os.listdir(video_dir) if f.startswith(vid_id)]
            if candidates:
                video_paths.append(os.path.join(video_dir, candidates[0]))
            else:
                video_paths.append(None)

    valid_count = sum(1 for p in video_paths if p is not None)
    print(f"Found {valid_count}/{len(video_ids)} video files")

    # ========== Step 1: 视频预处理 ==========
    print(f"\n{'='*40}")
    print("Step 1: Video Preprocessing")
    print(f"{'='*40}")

    preprocessor = VideoPreprocessor(config)
    video_data = []

    for i, (vid_id, vpath) in enumerate(zip(video_ids, video_paths)):
        if vpath is None or not os.path.exists(vpath):
            video_data.append({
                "video_id": vid_id,
                "frames": __import__("numpy").zeros(
                    (config["preprocessing"]["max_frames"],
                     config["preprocessing"]["frame_size"],
                     config["preprocessing"]["frame_size"], 3), dtype="uint8"),
                "segment_frames": [__import__("numpy").zeros(
                    (config["preprocessing"]["frame_size"],
                     config["preprocessing"]["frame_size"], 3), dtype="uint8")
                ] * config["preprocessing"]["num_segments"],
                "audio_path": None,
                "transcript": "",
                "ocr_text": "",
            })
            continue

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Processing {i+1}/{len(video_ids)}: {vid_id}")

        # 帧提取
        frames = preprocessor.extract_frames(vpath)
        segment_frames = preprocessor.extract_segment_frames(vpath)

        # 音频提取
        audio_path = preprocessor.extract_audio(vpath, audio_dir)

        # ASR转写
        transcript_file = os.path.join(data_dir, "transcripts", f"{vid_id}.txt")
        if os.path.exists(transcript_file):
            with open(transcript_file, "r", encoding="utf-8") as f:
                transcript = f.read().strip()
        elif not args.skip_asr:
            transcript = preprocessor.transcribe(audio_path)
            # 保存转写结果
            ensure_dir(os.path.join(data_dir, "transcripts"))
            with open(transcript_file, "w", encoding="utf-8") as f:
                f.write(transcript)
        else:
            transcript = ""

        # OCR
        ocr_file = os.path.join(data_dir, "ocr_texts", f"{vid_id}.txt")
        if os.path.exists(ocr_file):
            with open(ocr_file, "r", encoding="utf-8") as f:
                ocr_text = f.read().strip()
        elif not args.skip_ocr:
            ocr_text = preprocessor.extract_ocr_text(frames)
            ensure_dir(os.path.join(data_dir, "ocr_texts"))
            with open(ocr_file, "w", encoding="utf-8") as f:
                f.write(ocr_text)
        else:
            ocr_text = ""

        video_data.append({
            "video_id": vid_id,
            "frames": frames,
            "segment_frames": segment_frames,
            "audio_path": audio_path,
            "transcript": transcript,
            "ocr_text": ocr_text,
        })

    # 释放Whisper显存
    preprocessor.unload_whisper()

    # ========== Step 2: 特征提取 ==========
    print(f"\n{'='*40}")
    print("Step 2: Feature Extraction (Offline)")
    print(f"{'='*40}")

    extractor = MultiModalFeatureExtractor(config, device)
    extractor.extract_all(video_data, features_dir)

    print(f"\n{'='*60}")
    print(f"All done! Features saved to: {features_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
