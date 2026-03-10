"""
视频预处理工具模块
负责从原始视频中提取帧、音频、执行ASR转写和OCR
"""
import os
import cv2
import numpy as np
import torch
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm

warnings.filterwarnings("ignore")


class VideoPreprocessor:
    """
    视频预处理器
    - 提取关键帧
    - 提取音频
    - ASR转写 (Whisper)
    - OCR提取屏幕文字 (PaddleOCR)
    """

    def __init__(self, config: dict):
        self.max_frames = config["preprocessing"]["max_frames"]
        self.frame_size = config["preprocessing"]["frame_size"]
        self.sample_rate = config["preprocessing"]["sample_rate"]
        self.max_audio_length = config["preprocessing"]["max_audio_length"]
        self.num_segments = config["preprocessing"]["num_segments"]

        self._whisper_model = None
        self._ocr_model = None

    # ===================== 帧提取 =====================

    def extract_frames(self, video_path: str) -> np.ndarray:
        """
        从视频中均匀采样帧
        Returns: np.ndarray of shape (num_frames, H, W, 3) in RGB
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[Warning] Cannot open video: {video_path}")
            return np.zeros((self.max_frames, self.frame_size, self.frame_size, 3), dtype=np.uint8)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return np.zeros((self.max_frames, self.frame_size, self.frame_size, 3), dtype=np.uint8)

        # 均匀采样帧索引
        indices = np.linspace(0, total_frames - 1, self.max_frames, dtype=int)
        frames = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.frame_size, self.frame_size))
                frames.append(frame)
            else:
                frames.append(np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8))

        cap.release()

        # 不足max_frames则padding
        while len(frames) < self.max_frames:
            frames.append(np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8))

        return np.array(frames[:self.max_frames])

    def extract_segment_frames(self, video_path: str) -> List[np.ndarray]:
        """
        将视频分成 num_segments 个片段, 每段提取一个代表帧
        用于片段级时序建模
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)] * self.num_segments

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return [np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)] * self.num_segments

        segment_size = total_frames // self.num_segments
        frames = []

        for seg in range(self.num_segments):
            mid_idx = seg * segment_size + segment_size // 2
            mid_idx = min(mid_idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.frame_size, self.frame_size))
                frames.append(frame)
            else:
                frames.append(np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8))

        cap.release()
        return frames

    # ===================== 音频提取 =====================

    def extract_audio(self, video_path: str, output_dir: str = None) -> Optional[str]:
        """
        从视频中提取音频为WAV文件
        Returns: 音频文件路径
        """
        if output_dir is None:
            output_dir = tempfile.gettempdir()

        video_name = Path(video_path).stem
        audio_path = os.path.join(output_dir, f"{video_name}.wav")

        if os.path.exists(audio_path):
            return audio_path

        try:
            cmd = [
                "ffmpeg", "-i", video_path,
                "-ac", "1",                          # mono
                "-ar", str(self.sample_rate),         # sample rate
                "-t", str(self.max_audio_length),     # max duration
                "-y",                                 # overwrite
                "-loglevel", "error",
                audio_path
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            return audio_path
        except (subprocess.CalledProcessError, FileNotFoundError):
            print(f"[Warning] Cannot extract audio from: {video_path}")
            return None

    def load_audio_waveform(self, audio_path: str) -> Optional[np.ndarray]:
        """加载音频波形"""
        try:
            import librosa
            waveform, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True,
                                        duration=self.max_audio_length)
            return waveform
        except Exception as e:
            print(f"[Warning] Cannot load audio: {audio_path}, {e}")
            return None

    # ===================== ASR 转写 =====================

    def transcribe(self, audio_path: str) -> str:
        """
        使用 Whisper 进行语音转文字
        懒加载模型以节省显存
        """
        if audio_path is None or not os.path.exists(audio_path):
            return ""

        if self._whisper_model is None:
            import whisper
            print("[ASR] Loading Whisper-small model...")
            self._whisper_model = whisper.load_model("small")
            print("[ASR] Whisper loaded.")

        try:
            result = self._whisper_model.transcribe(audio_path, language="en",
                                                     fp16=torch.cuda.is_available())
            return result.get("text", "").strip()
        except Exception as e:
            print(f"[Warning] ASR failed for {audio_path}: {e}")
            return ""

    def unload_whisper(self):
        """释放Whisper模型显存"""
        if self._whisper_model is not None:
            del self._whisper_model
            self._whisper_model = None
            torch.cuda.empty_cache()
            print("[ASR] Whisper unloaded.")

    # ===================== OCR =====================

    def extract_ocr_text(self, frames: np.ndarray) -> str:
        """
        对视频帧执行OCR, 提取屏幕文字
        PaddleOCR 在 CPU 上即可运行
        """
        if self._ocr_model is None:
            try:
                from paddleocr import PaddleOCR
                self._ocr_model = PaddleOCR(use_angle_cls=True, lang="en",
                                             use_gpu=False, show_log=False)
                print("[OCR] PaddleOCR loaded.")
            except ImportError:
                print("[Warning] PaddleOCR not installed. Skipping OCR.")
                return ""

        all_texts = []
        # 均匀取几帧做OCR (不需要每帧都做)
        sample_indices = np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)

        for idx in sample_indices:
            frame = frames[idx]
            if frame.sum() == 0:
                continue
            try:
                result = self._ocr_model.ocr(frame, cls=True)
                if result and result[0]:
                    for line in result[0]:
                        if line and len(line) >= 2 and line[1]:
                            text = line[1][0] if isinstance(line[1], (list, tuple)) else str(line[1])
                            if len(text.strip()) > 1:
                                all_texts.append(text.strip())
            except Exception:
                continue

        # 去重并拼接
        unique_texts = list(dict.fromkeys(all_texts))
        return " ".join(unique_texts)

    # ===================== 批量预处理 =====================

    def preprocess_video(self, video_path: str, audio_dir: str) -> Dict:
        """
        对单个视频执行完整预处理
        Returns: dict with frames, segment_frames, audio_path, transcript, ocr_text
        """
        # 1. 提取帧
        frames = self.extract_frames(video_path)
        segment_frames = self.extract_segment_frames(video_path)

        # 2. 提取音频
        audio_path = self.extract_audio(video_path, audio_dir)

        # 3. ASR转写
        transcript = self.transcribe(audio_path)

        # 4. OCR
        ocr_text = self.extract_ocr_text(frames)

        return {
            "frames": frames,
            "segment_frames": segment_frames,
            "audio_path": audio_path,
            "transcript": transcript,
            "ocr_text": ocr_text,
        }
