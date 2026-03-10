"""
训练器模块
支持三阶段训练: baseline → contrastive → full
包含: 混合精度, 学习率调度, 早停, 梯度裁剪, TensorBoard日志
"""
import os
import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Dict, Optional

from ..evaluation.metrics import compute_metrics
from ..utils import AverageMeter, save_checkpoint, ensure_dir, get_checkpoint_path


class Trainer:
    """多模态模型训练器"""

    def __init__(self, model: nn.Module, config: dict, device: torch.device,
                 criterion: nn.Module, fold_idx: int = 0):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.criterion = criterion.to(device)
        self.fold_idx = fold_idx

        train_cfg = config["training"]

        # 优化器
        self.optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(criterion.parameters()),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )

        # 学习率调度
        self.epochs = train_cfg["epochs"]
        self.contrastive_schedule = self._build_contrastive_schedule()
        self.scheduler = self._build_scheduler(train_cfg)

        # 混合精度
        self.use_amp = train_cfg["use_amp"]
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

        # 梯度裁剪
        self.grad_clip = train_cfg["gradient_clip"]

        # 早停
        self.patience = train_cfg["early_stopping_patience"]
        self.best_metric = 0.0
        self.no_improve = 0

        # 日志
        log_dir = os.path.join(config["paths"]["log_dir"], f"fold{fold_idx}")
        ensure_dir(log_dir)
        self.writer = SummaryWriter(log_dir)

        # 保存路径
        self.ckpt_dir = config["paths"]["checkpoint_dir"]
        ensure_dir(self.ckpt_dir)
        self.ckpt_path = get_checkpoint_path(self.ckpt_dir, self.model.phase, self.fold_idx)

        self.primary_metric = config["evaluation"]["primary_metric"]

    def _build_scheduler(self, train_cfg):
        sched_type = train_cfg["scheduler"]
        if sched_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs,
            )
        elif sched_type == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=10, gamma=0.5,
            )
        elif sched_type == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", patience=5, factor=0.5,
            )
        return None

    def _build_contrastive_schedule(self) -> Dict[str, int]:
        if self.model.phase != "contrastive" or not getattr(self.model, "use_contrastive", False):
            return {"stage1": 0, "stage2": 0}

        contrastive_cfg = self.config["model"]["contrastive"]
        stage1_epochs = max(0, int(contrastive_cfg.get("stage1_epochs", 0)))
        stage2_epochs = max(0, int(contrastive_cfg.get("stage2_epochs", 0)))
        scheduled_epochs = stage1_epochs + stage2_epochs
        if scheduled_epochs > 0:
            self.epochs = scheduled_epochs
        return {"stage1": stage1_epochs, "stage2": stage2_epochs}

    def _get_contrastive_stage(self, epoch: int) -> Optional[str]:
        if self.model.phase != "contrastive" or not getattr(self.model, "use_contrastive", False):
            return None
        if epoch <= self.contrastive_schedule["stage1"]:
            return "stage1"
        return "stage2"

    def train_epoch(self, dataloader, contrastive_stage: Optional[str] = None) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        loss_meter = AverageMeter()
        all_preds, all_labels = [], []

        pbar = tqdm(dataloader, desc="Training", leave=False)
        for batch in pbar:
            # 移到GPU
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            self.optimizer.zero_grad()

            # 前向
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(batch)
                losses = self.criterion(
                    outputs, batch,
                    phase=self.model.phase,
                    contrastive_stage=contrastive_stage,
                )
                total_loss = losses["total_loss"]

            # 反向
            self.scaler.scale(total_loss).backward()

            # 梯度裁剪
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 记录
            loss_meter.update(total_loss.item(), batch["label"].size(0))
            preds = outputs["logits"].argmax(dim=-1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].cpu().tolist())

            pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})

        metrics = compute_metrics(all_preds, all_labels, self.config)
        metrics["loss"] = loss_meter.avg
        return metrics

    @torch.no_grad()
    def evaluate(self, dataloader) -> Dict[str, float]:
        """评估"""
        self.model.eval()
        loss_meter = AverageMeter()
        all_preds, all_labels, all_probs = [], [], []

        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(batch)
                losses = self.criterion(outputs, batch, phase=self.model.phase)

            loss_meter.update(losses["total_loss"].item(), batch["label"].size(0))

            probs = torch.softmax(outputs["logits"], dim=-1).cpu()
            preds = probs.argmax(dim=-1)

            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].cpu().tolist())
            all_probs.extend(probs.tolist())

        metrics = compute_metrics(all_preds, all_labels, self.config, all_probs)
        metrics["loss"] = loss_meter.avg
        return metrics

    def train(self, train_loader, val_loader, test_loader=None) -> Dict:
        """
        完整训练流程
        Returns: 最终测试集指标
        """
        print(f"\n{'='*60}")
        print(f"Training Fold {self.fold_idx} | Phase: {self.model.phase}")
        print(f"{'='*60}")

        best_val_metrics = {}
        current_contrastive_stage = None

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            contrastive_stage = self._get_contrastive_stage(epoch)
            if contrastive_stage is not None:
                self.model.set_contrastive_stage(contrastive_stage)
                if contrastive_stage != current_contrastive_stage:
                    print(f"  → Contrastive stage switched to: {contrastive_stage}")
                    current_contrastive_stage = contrastive_stage

            # 训练
            train_metrics = self.train_epoch(train_loader, contrastive_stage)

            # 验证
            val_metrics = self.evaluate(val_loader)

            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics[self.primary_metric])
                else:
                    self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            # 打印
            print(f"Epoch {epoch:3d}/{self.epochs} ({elapsed:.1f}s) | "
                  f"LR: {lr:.6f} | "
                  f"Train Loss: {train_metrics['loss']:.4f} | "
                  f"Val Loss: {val_metrics['loss']:.4f} | "
                  f"Val {self.primary_metric}: {val_metrics[self.primary_metric]:.4f}")

            # TensorBoard
            for k, v in train_metrics.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)
            self.writer.add_scalar("lr", lr, epoch)

            # 早停 + 保存最佳
            primary = val_metrics[self.primary_metric]
            if primary > self.best_metric:
                self.best_metric = primary
                self.no_improve = 0
                best_val_metrics = val_metrics

                save_checkpoint(self.model, self.optimizer, epoch, val_metrics, self.ckpt_path)
                print(f"  → Best model saved! {self.primary_metric}={primary:.4f}")
            else:
                self.no_improve += 1
                if self.no_improve >= self.patience:
                    print(f"  → Early stopping at epoch {epoch}")
                    break

        # 测试
        test_metrics = {}
        if test_loader is not None:
            # 加载最佳模型
            if os.path.exists(self.ckpt_path):
                ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt["model_state_dict"])

            test_metrics = self.evaluate(test_loader)
            print(f"\n{'='*40}")
            print(f"Test Results (Fold {self.fold_idx}):")
            for k, v in test_metrics.items():
                print(f"  {k}: {v:.4f}")
            print(f"{'='*40}")

        self.writer.close()
        return {"val": best_val_metrics, "test": test_metrics}
