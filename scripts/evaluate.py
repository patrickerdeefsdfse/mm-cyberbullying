"""
评估入口脚本
用法:
  python scripts/evaluate.py --config config/default.yaml --phase full --fold 0
  python scripts/evaluate.py --config config/default.yaml --checkpoint outputs/checkpoints/full_fold0.pt
"""
import os
import sys
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve, auc

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.utils import load_config, set_seed, get_device, ensure_dir, get_checkpoint_path
from src.data.dataset import load_annotations, create_dataloaders
from src.models import build_model
from src.evaluation.metrics import compute_metrics, print_classification_report


def plot_confusion_matrix(labels, preds, label_names, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")


def plot_roc_curve(labels, probs, save_path):
    """绘制ROC曲线"""
    probs = np.array(probs)
    if probs.shape[1] == 2:
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"ROC curve saved to: {save_path}")


def plot_importance_weights(weights_list, labels_list, save_path):
    """绘制片段重要性权重分布 (仇恨 vs 非仇恨)"""
    if not weights_list:
        return

    weights_arr = np.array(weights_list)
    labels_arr = np.array(labels_list)
    num_segments = weights_arr.shape[1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for cls_idx, (cls_name, ax) in enumerate(zip(["Non-Hate", "Hate"], axes)):
        mask = labels_arr == cls_idx
        if mask.sum() == 0:
            continue
        cls_weights = weights_arr[mask]
        mean_w = cls_weights.mean(axis=0)
        std_w = cls_weights.std(axis=0)

        x = range(num_segments)
        ax.bar(x, mean_w, yerr=std_w, capsize=3, color=["#4CAF50", "#F44336"][cls_idx], alpha=0.7)
        ax.set_xlabel("Segment Index")
        ax.set_ylabel("Importance Weight")
        ax.set_title(f"{cls_name} Videos - Segment Importance")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Importance weights saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="评估模型")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--phase", type=str, default="full")
    parser.add_argument("--dataset", type=str, default="hatemm")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["dataset"]["seed"])
    device = get_device(config["device"]["gpu_id"])

    # 数据
    annotation_file = os.path.join(config["paths"]["raw_dir"], args.dataset, "annotations.csv")
    features_dir = os.path.join(config["paths"]["features_dir"], args.dataset)
    video_ids, labels, aux_labels = load_annotations(annotation_file, config, return_aux=True)

    _, _, test_loader = create_dataloaders(
        video_ids, labels, features_dir, config, args.fold, aux_labels=aux_labels
    )

    # 模型
    model = build_model(config, phase=args.phase)
    checkpoint_path = args.checkpoint or get_checkpoint_path(
        config["paths"]["checkpoint_dir"], args.phase, args.fold
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    # 评估
    all_preds, all_labels, all_probs = [], [], []
    all_importance_weights = []

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            outputs = model(batch)

            probs = torch.softmax(outputs["logits"], dim=-1).cpu().numpy()
            preds = probs.argmax(axis=-1)

            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].cpu().tolist())
            all_probs.extend(probs.tolist())

            if "importance_weights" in outputs:
                all_importance_weights.extend(
                    outputs["importance_weights"].cpu().numpy().tolist()
                )

    # 指标
    metrics = compute_metrics(all_preds, all_labels, config, all_probs)

    # 标签名称
    label_names = list(config["dataset"]["label_map"].keys())
    print_classification_report(all_preds, all_labels, label_names)

    # 保存可视化
    vis_dir = os.path.join(config["paths"]["output_dir"], "visualizations")
    ensure_dir(vis_dir)
    prefix = f"{args.phase}_fold{args.fold}"

    plot_confusion_matrix(all_labels, all_preds, label_names,
                          os.path.join(vis_dir, f"{prefix}_confusion_matrix.png"))
    plot_roc_curve(all_labels, all_probs,
                   os.path.join(vis_dir, f"{prefix}_roc_curve.png"))

    if all_importance_weights:
        plot_importance_weights(all_importance_weights, all_labels,
                                os.path.join(vis_dir, f"{prefix}_segment_importance.png"))

    # 保存指标
    metrics_file = os.path.join(config["paths"]["output_dir"], f"eval_metrics_{prefix}.json")
    with open(metrics_file, "w") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
