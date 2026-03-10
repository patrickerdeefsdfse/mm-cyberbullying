"""
快速测试脚本
用合成数据验证项目安装正确, 所有模块可正常运行
用法: python scripts/quick_test.py
"""
import os
import sys
import torch
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, set_seed, get_device, ensure_dir


def test_model():
    """用随机数据测试模型前向传播"""
    print("\n" + "=" * 50)
    print("Testing Model Forward Pass")
    print("=" * 50)

    config = load_config("config/default.yaml")
    device = get_device(config["device"]["gpu_id"])

    # 测试三个阶段
    for phase in ["baseline", "contrastive", "full"]:
        print(f"\n--- Phase: {phase} ---")
        from src.models import build_model
        model = build_model(config, phase=phase).to(device)

        # 随机batch
        batch_size = 4
        batch = {
            "visual": torch.randn(batch_size, 768).to(device),
            "audio": torch.randn(batch_size, 768).to(device),
            "text": torch.randn(batch_size, 768).to(device),
            "ocr": torch.randn(batch_size, 768).to(device),
            "segments": torch.randn(batch_size, config["preprocessing"]["num_segments"], 768).to(device),
            "label": torch.randint(0, config["dataset"]["num_classes"], (batch_size,)).to(device),
        }

        # 训练模式
        model.train()
        outputs = model(batch)
        print(f"  [Train] logits shape: {outputs['logits'].shape}")
        if "contrastive_loss" in outputs:
            print(f"  [Train] contrastive_loss: {outputs['contrastive_loss'].item():.4f}")
        if "importance_weights" in outputs:
            print(f"  [Train] importance_weights shape: {outputs['importance_weights'].shape}")

        # 评估模式
        model.eval()
        with torch.no_grad():
            outputs = model(batch)
        print(f"  [Eval] logits shape: {outputs['logits'].shape}")

        # 测试损失计算
        from src.training.losses import MultiTaskLoss
        criterion = MultiTaskLoss(config).to(device)
        model.train()
        outputs = model(batch)
        losses = criterion(outputs, batch)
        print(f"  [Loss] total_loss: {losses['total_loss'].item():.4f}")

        # 清理
        del model
        torch.cuda.empty_cache()

    print("\n✅ Model tests passed!")


def test_dataset():
    """测试数据集加载 (使用合成特征)"""
    print("\n" + "=" * 50)
    print("Testing Dataset Loading")
    print("=" * 50)

    config = load_config("config/default.yaml")

    # 创建合成特征
    test_dir = "data/features/test_synthetic"
    for subdir in ["visual", "audio", "text", "ocr", "segment"]:
        ensure_dir(os.path.join(test_dir, subdir))

    num_samples = 20
    video_ids = [f"test_{i:04d}" for i in range(num_samples)]
    labels = [0] * 10 + [1] * 10

    for vid_id in video_ids:
        torch.save(torch.randn(1, 768), os.path.join(test_dir, "visual", f"{vid_id}_visual.pt"))
        torch.save(torch.randn(1, 768), os.path.join(test_dir, "audio", f"{vid_id}_audio.pt"))
        torch.save(torch.randn(1, 768), os.path.join(test_dir, "text", f"{vid_id}_text.pt"))
        torch.save(torch.randn(1, 768), os.path.join(test_dir, "ocr", f"{vid_id}_ocr.pt"))
        torch.save(torch.randn(config["preprocessing"]["num_segments"], 768),
                   os.path.join(test_dir, "segment", f"{vid_id}_segment.pt"))

    from src.data.dataset import MultiModalDataset
    from torch.utils.data import DataLoader

    dataset = MultiModalDataset(video_ids, labels, test_dir, config)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    batch = next(iter(loader))
    print(f"  Batch keys: {list(batch.keys())}")
    print(f"  Visual shape: {batch['visual'].shape}")
    print(f"  Segments shape: {batch['segments'].shape}")
    print(f"  Labels: {batch['label'].tolist()}")

    # 清理
    import shutil
    shutil.rmtree(test_dir)

    print("✅ Dataset tests passed!")


def test_metrics():
    """测试评估指标"""
    print("\n" + "=" * 50)
    print("Testing Metrics")
    print("=" * 50)

    config = load_config("config/default.yaml")
    from src.evaluation.metrics import compute_metrics

    preds = [0, 1, 1, 0, 1, 0, 1, 1, 0, 0]
    labels = [0, 1, 0, 0, 1, 1, 1, 1, 0, 0]
    probs = [[0.8, 0.2], [0.3, 0.7], [0.4, 0.6], [0.9, 0.1], [0.2, 0.8],
             [0.6, 0.4], [0.3, 0.7], [0.1, 0.9], [0.7, 0.3], [0.85, 0.15]]

    metrics = compute_metrics(preds, labels, config, probs)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print("✅ Metrics tests passed!")


def check_gpu():
    """检查GPU状态"""
    print("\n" + "=" * 50)
    print("GPU Status")
    print("=" * 50)

    if torch.cuda.is_available():
        print(f"  CUDA available: True")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"  CUDA version: {torch.version.cuda}")
    else:
        print(f"  CUDA available: False (will use CPU)")

    print(f"  PyTorch version: {torch.__version__}")


def main():
    print("MM-CyberBully Quick Test")
    print("=" * 50)

    check_gpu()
    test_metrics()
    test_dataset()
    test_model()

    print("\n" + "=" * 50)
    print("All tests passed! Project is ready.")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Download a dataset (e.g., HateMM from Zenodo)")
    print("2. Place videos in data/raw/hatemm/videos/")
    print("3. Create data/raw/hatemm/annotations.csv")
    print("4. Run: python scripts/extract_features.py --dataset hatemm")
    print("5. Run: python scripts/train.py --phase baseline")


if __name__ == "__main__":
    main()
