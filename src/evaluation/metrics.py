"""
评估指标模块
包含分类任务的标准指标: Accuracy, Macro-F1, Weighted-F1, Precision, Recall, AUROC
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from typing import Dict, List, Optional


def compute_metrics(preds: List[int], labels: List[int], config: dict,
                    probs: Optional[List] = None) -> Dict[str, float]:
    """
    计算所有评估指标

    Args:
        preds: 预测标签列表
        labels: 真实标签列表
        config: 配置dict
        probs: 预测概率 (用于AUROC)
    Returns:
        dict of metric_name → value
    """
    preds = np.array(preds)
    labels = np.array(labels)

    metrics = {}

    # Accuracy
    metrics["accuracy"] = accuracy_score(labels, preds)

    # F1 Scores
    num_classes = config["dataset"]["num_classes"]
    average = "binary" if num_classes == 2 else "macro"

    metrics["macro_f1"] = f1_score(labels, preds, average="macro", zero_division=0)
    metrics["weighted_f1"] = f1_score(labels, preds, average="weighted", zero_division=0)
    metrics["precision"] = precision_score(labels, preds, average="macro", zero_division=0)
    metrics["recall"] = recall_score(labels, preds, average="macro", zero_division=0)

    # AUROC (需要概率)
    if probs is not None:
        try:
            probs_arr = np.array(probs)
            if num_classes == 2:
                metrics["auroc"] = roc_auc_score(labels, probs_arr[:, 1])
            else:
                metrics["auroc"] = roc_auc_score(labels, probs_arr, multi_class="ovr",
                                                  average="macro")
        except (ValueError, IndexError):
            metrics["auroc"] = 0.0
    else:
        metrics["auroc"] = 0.0

    return metrics


def print_classification_report(preds: List[int], labels: List[int],
                                 label_names: Optional[List[str]] = None):
    """打印详细分类报告"""
    print("\n" + "=" * 50)
    print("Classification Report:")
    print("=" * 50)
    print(classification_report(labels, preds, target_names=label_names, zero_division=0))

    print("Confusion Matrix:")
    cm = confusion_matrix(labels, preds)
    print(cm)
    print("=" * 50)
