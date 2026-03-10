"""
PyTorch Dataset 模块
加载预提取的多模态特征用于训练融合网络
"""
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from typing import Dict, List, Tuple, Optional


class MultiModalDataset(Dataset):
    """
    多模态特征数据集
    加载离线预提取的 visual / audio / text / ocr / segment 特征
    """

    def __init__(self, video_ids: List[str], labels: List[int],
                 features_dir: str, config: dict,
                 sentiment_labels: Optional[List[int]] = None,
                 severity_labels: Optional[List[int]] = None):
        self.video_ids = video_ids
        self.labels = labels
        self.features_dir = features_dir
        self.config = config
        self.sentiment_labels = sentiment_labels
        self.severity_labels = severity_labels

        # 特征子目录
        self.visual_dir = os.path.join(features_dir, "visual")
        self.audio_dir = os.path.join(features_dir, "audio")
        self.text_dir = os.path.join(features_dir, "text")
        self.ocr_dir = os.path.join(features_dir, "ocr")
        self.segment_dir = os.path.join(features_dir, "segment")

        self.feat_dim = 768  # ViT-base / BERT-base 输出维度
        self.num_segments = config["preprocessing"]["num_segments"]

    def __len__(self):
        return len(self.video_ids)

    def _load_feature(self, directory: str, video_id: str, suffix: str) -> torch.Tensor:
        """安全加载特征文件, 文件不存在则返回零向量"""
        path = os.path.join(directory, f"{video_id}_{suffix}.pt")
        if os.path.exists(path):
            feat = torch.load(path, map_location="cpu", weights_only=True)
            if feat.dim() == 1:
                feat = feat.unsqueeze(0)
            return feat.float()
        return torch.zeros(1, self.feat_dim)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        vid_id = self.video_ids[idx]

        # 加载各模态特征
        visual_feat = self._load_feature(self.visual_dir, vid_id, "visual")   # (N_frames, 768)
        audio_feat = self._load_feature(self.audio_dir, vid_id, "audio")      # (1, 768)
        text_feat = self._load_feature(self.text_dir, vid_id, "text")         # (1, 768)
        ocr_feat = self._load_feature(self.ocr_dir, vid_id, "ocr")           # (1, 768)
        segment_feat = self._load_feature(self.segment_dir, vid_id, "segment")  # (N_seg, 768)

        # 视觉特征: 平均池化到单向量 (用于CMA等)
        visual_pooled = visual_feat.mean(dim=0, keepdim=True)  # (1, 768)

        # 片段特征: padding/截断到固定长度
        if segment_feat.shape[0] < self.num_segments:
            pad = torch.zeros(self.num_segments - segment_feat.shape[0], self.feat_dim)
            segment_feat = torch.cat([segment_feat, pad], dim=0)
        else:
            segment_feat = segment_feat[:self.num_segments]

        # 构建样本
        sample = {
            "video_id": vid_id,
            "visual": visual_pooled.squeeze(0),       # (768,)
            "audio": audio_feat.squeeze(0),            # (768,)
            "text": text_feat.squeeze(0),              # (768,)
            "ocr": ocr_feat.squeeze(0),                # (768,)
            "segments": segment_feat,                   # (num_segments, 768)
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }

        # 可选辅助标签
        if self.sentiment_labels is not None:
            sample["sentiment"] = torch.tensor(self.sentiment_labels[idx], dtype=torch.long)
        if self.severity_labels is not None:
            sample["severity"] = torch.tensor(self.severity_labels[idx], dtype=torch.long)

        return sample


def _find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    """按候选名查找列名，忽略大小写。"""
    lowered = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _map_labels(series: pd.Series, label_map: Optional[Dict[str, int]] = None) -> List[int]:
    """支持整数标签或字符串标签映射。"""
    try:
        return series.astype(int).tolist()
    except ValueError:
        if not label_map:
            raise

        normalized_map = {str(key).strip().lower(): int(value) for key, value in label_map.items()}
        mapped = []
        for value in series.tolist():
            key = str(value).strip().lower()
            if key not in normalized_map:
                raise ValueError(f"Unknown label value: {value}")
            mapped.append(normalized_map[key])
        return mapped


def load_annotations(annotation_path: str, config: dict,
                     return_aux: bool = False) -> Tuple[List[str], List[int]]:
    """
    加载标注文件
    支持多种格式:
    - CSV: video_id, label
    - 可以根据具体数据集格式扩展
    """
    df = pd.read_csv(annotation_path)

    # 自动检测列名
    id_col = _find_column(df.columns.tolist(), ["video_id", "id", "filename", "video_name", "video"])
    label_col = _find_column(df.columns.tolist(), ["label", "class", "category", "target"])

    if id_col is None:
        id_col = df.columns[0]
    if label_col is None:
        if len(df.columns) < 2:
            raise ValueError(f"Annotation file must include a label column: {annotation_path}")
        label_col = df.columns[1]

    video_ids = df[id_col].astype(str).tolist()
    labels = _map_labels(df[label_col], config["dataset"].get("label_map"))

    aux_labels = {}
    aux_specs = {
        "sentiment": ["sentiment", "sentiment_label", "emotion", "emotion_label"],
        "severity": ["severity", "severity_label", "intensity"],
    }
    for aux_name, candidates in aux_specs.items():
        aux_col = _find_column(df.columns.tolist(), candidates)
        if aux_col is None:
            continue
        if df[aux_col].isna().any():
            print(f"[Data] Ignoring '{aux_col}' because it contains missing values.")
            continue
        aux_labels[aux_name] = df[aux_col].astype(int).tolist()

    if return_aux:
        return video_ids, labels, aux_labels
    return video_ids, labels


def create_dataloaders(video_ids: List[str], labels: List[int],
                       features_dir: str, config: dict,
                       fold_idx: int = 0,
                       aux_labels: Optional[Dict[str, List[int]]] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建训练/验证/测试 DataLoader (K-Fold 交叉验证)
    """
    seed = config["dataset"]["seed"]
    n_folds = config["training"]["num_folds"]
    batch_size = config["training"]["batch_size"]
    num_workers = config["device"]["num_workers"]
    pin_memory = config["device"]["pin_memory"]

    video_ids = np.array(video_ids)
    labels = np.array(labels)
    aux_labels = aux_labels or {}

    _, class_counts = np.unique(labels, return_counts=True)
    min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0
    if n_folds > len(video_ids) or n_folds > min_class_count:
        raise ValueError(
            f"Cannot create {n_folds}-fold split from {len(video_ids)} samples. "
            f"Minimum samples in a class: {min_class_count}."
        )

    # K-Fold 分层采样
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(skf.split(video_ids, labels))

    # 当前fold的训练/测试划分
    train_val_idx, test_idx = splits[fold_idx]

    # 从训练集中再分出验证集 (约10%用于验证)
    total_train_val = len(train_val_idx)
    if total_train_val <= 1:
        raise ValueError("Not enough training samples to create a validation split.")

    effective_val_ratio = config["dataset"]["val_ratio"] / (
        config["dataset"]["train_ratio"] + config["dataset"]["val_ratio"]
    )
    val_size = max(1, int(round(total_train_val * effective_val_ratio)))
    val_size = min(val_size, total_train_val - 1)
    np.random.seed(seed)
    np.random.shuffle(train_val_idx)
    val_idx = train_val_idx[:val_size]
    train_idx = train_val_idx[val_size:]

    def _slice_optional(name: str, indices: np.ndarray) -> Optional[List[int]]:
        values = aux_labels.get(name)
        if values is None:
            return None
        return np.array(values)[indices].tolist()

    # 创建 Dataset
    train_dataset = MultiModalDataset(
        video_ids[train_idx].tolist(), labels[train_idx].tolist(),
        features_dir, config,
        sentiment_labels=_slice_optional("sentiment", train_idx),
        severity_labels=_slice_optional("severity", train_idx),
    )
    val_dataset = MultiModalDataset(
        video_ids[val_idx].tolist(), labels[val_idx].tolist(),
        features_dir, config,
        sentiment_labels=_slice_optional("sentiment", val_idx),
        severity_labels=_slice_optional("severity", val_idx),
    )
    test_dataset = MultiModalDataset(
        video_ids[test_idx].tolist(), labels[test_idx].tolist(),
        features_dir, config,
        sentiment_labels=_slice_optional("sentiment", test_idx),
        severity_labels=_slice_optional("severity", test_idx),
    )

    # 创建 DataLoader
    drop_last = len(train_dataset) >= batch_size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)

    print(f"[Data] Fold {fold_idx}: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    return train_loader, val_loader, test_loader
