"""
训练入口脚本
用法:
  python scripts/train.py --config config/default.yaml --phase baseline
  python scripts/train.py --config config/default.yaml --phase contrastive
  python scripts/train.py --config config/default.yaml --phase full
"""
import os
import sys
import argparse
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.utils import load_config, set_seed, get_device, ensure_dir, get_checkpoint_path
from src.data.dataset import load_annotations, create_dataloaders
from src.models import build_model
from src.training import Trainer, MultiTaskLoss


def load_matching_weights(model, checkpoint_path: str, description: str):
    """按形状匹配地加载上一阶段权重。"""
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return

    print(f"Loading {description} weights from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_dict = model.state_dict()
    pretrained = {
        key: value for key, value in ckpt["model_state_dict"].items()
        if key in model_dict and value.shape == model_dict[key].shape
    }
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)
    print(f"  Loaded {len(pretrained)}/{len(model_dict)} layers")


def main():
    parser = argparse.ArgumentParser(description="训练多模态分类器")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--phase", type=str, default="baseline",
                        choices=["baseline", "contrastive", "full"])
    parser.add_argument("--dataset", type=str, default="hatemm")
    parser.add_argument("--fold", type=int, default=None,
                        help="指定单个fold训练, None=全部fold")
    parser.add_argument("--resume", type=str, default=None,
                        help="从检查点恢复训练")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["dataset"]["seed"])
    device = get_device(config["device"]["gpu_id"])

    # 数据路径
    annotation_file = os.path.join(config["paths"]["raw_dir"], args.dataset, "annotations.csv")
    features_dir = os.path.join(config["paths"]["features_dir"], args.dataset)

    # 检查特征是否已提取
    if not os.path.exists(features_dir):
        print(f"[ERROR] Features not found at: {features_dir}")
        print(f"Please run feature extraction first:")
        print(f"  python scripts/extract_features.py --config {args.config} --dataset {args.dataset}")
        return

    print(f"\n{'='*60}")
    print(f"Training Phase: {args.phase}")
    print(f"Dataset: {args.dataset}")
    print(f"Features: {features_dir}")
    print(f"{'='*60}")

    # 加载标注
    video_ids, labels, aux_labels = load_annotations(annotation_file, config, return_aux=True)
    print(f"Total samples: {len(video_ids)}")
    print(f"Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    if config["model"]["multitask"]["enabled"] and not aux_labels:
        print("[Warning] Multitask heads are enabled, but no sentiment/severity labels were found.")
        print("          Training will fall back to the main classification loss only.")

    # K-Fold 交叉验证
    num_folds = config["training"]["num_folds"]
    if args.fold is not None:
        folds = [args.fold]
    else:
        folds = range(num_folds)

    all_results = []

    for fold_idx in folds:
        print(f"\n{'#'*60}")
        print(f"# Fold {fold_idx + 1}/{num_folds}")
        print(f"{'#'*60}")

        # 创建数据加载器
        train_loader, val_loader, test_loader = create_dataloaders(
            video_ids, labels, features_dir, config, fold_idx, aux_labels=aux_labels
        )

        # 构建模型
        model = build_model(config, phase=args.phase)

        # 如果是阶段性训练, 可以从前一阶段加载权重
        if args.resume:
            load_matching_weights(model, args.resume, "resume")
        elif args.phase == "contrastive":
            prev_ckpt = get_checkpoint_path(config["paths"]["checkpoint_dir"], "baseline", fold_idx)
            load_matching_weights(model, prev_ckpt, "baseline")
        elif args.phase == "full":
            prev_ckpts = [
                ("contrastive", get_checkpoint_path(config["paths"]["checkpoint_dir"], "contrastive", fold_idx)),
                ("baseline", get_checkpoint_path(config["paths"]["checkpoint_dir"], "baseline", fold_idx)),
            ]
            for prev_phase, prev_ckpt in prev_ckpts:
                if os.path.exists(prev_ckpt):
                    load_matching_weights(model, prev_ckpt, prev_phase)
                    break

        # 损失函数
        criterion = MultiTaskLoss(config)

        # 训练器
        trainer = Trainer(model, config, device, criterion, fold_idx)

        # 训练
        results = trainer.train(train_loader, val_loader, test_loader)
        all_results.append(results)

    # ========== 汇总结果 ==========
    print(f"\n{'='*60}")
    print(f"Final Results ({args.phase}, {len(folds)} folds)")
    print(f"{'='*60}")

    if all_results and all_results[0]["test"]:
        test_metrics = [r["test"] for r in all_results if r["test"]]
        if test_metrics:
            for key in test_metrics[0]:
                values = [m[key] for m in test_metrics]
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"  {key}: {mean_val:.4f} ± {std_val:.4f}")

            # 保存结果
            results_file = os.path.join(config["paths"]["output_dir"],
                                         f"results_{args.phase}_{args.dataset}.json")
            ensure_dir(os.path.dirname(results_file))
            with open(results_file, "w") as f:
                json.dump({
                    "phase": args.phase,
                    "dataset": args.dataset,
                    "folds": [
                        {k: float(v) for k, v in r["test"].items()}
                        for r in all_results if r["test"]
                    ],
                    "mean": {k: float(np.mean([m[k] for m in test_metrics]))
                             for k in test_metrics[0]},
                    "std": {k: float(np.std([m[k] for m in test_metrics]))
                            for k in test_metrics[0]},
                }, f, indent=2)
            print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
