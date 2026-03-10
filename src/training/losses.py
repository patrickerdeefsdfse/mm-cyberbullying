"""
损失函数模块
支持多任务学习 + 不确定性加权
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """
    多任务损失函数
    使用可学习的不确定性权重 (Kendall et al., 2018) 自动平衡各任务
    L_total = Σ (1/(2*σ²_i)) * L_i + log(σ_i)
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        multitask = config["model"]["multitask"]

        # 分类损失
        self.ce_loss = nn.CrossEntropyLoss()

        # 不确定性参数 (可学习)
        self.log_var_cls = nn.Parameter(torch.zeros(1))

        self.use_multitask = multitask["enabled"]
        if self.use_multitask:
            self.log_var_sent = nn.Parameter(torch.zeros(1))
            self.log_var_sev = nn.Parameter(torch.zeros(1))

            self.task_weights = {
                "classification": multitask["tasks"]["classification"]["weight"],
                "sentiment": multitask["tasks"]["sentiment"]["weight"],
                "severity": multitask["tasks"]["severity"]["weight"],
            }

    def forward(self, outputs: dict, batch: dict,
                phase: str = "full",
                contrastive_stage: str = None) -> dict:
        """
        计算总损失

        Args:
            outputs: 模型输出 dict
            batch: 数据批次 dict
        Returns:
            dict with total_loss and individual losses
        """
        losses = {}

        # 主任务: 分类
        cls_loss = self.ce_loss(outputs["logits"], batch["label"])
        losses["cls_loss"] = cls_loss
        stage1_only = (phase == "contrastive" and contrastive_stage == "stage1")
        if stage1_only:
            total_loss = cls_loss.detach()
        else:
            precision_cls = torch.exp(-self.log_var_cls)
            total_loss = precision_cls * cls_loss + self.log_var_cls

        # 对比学习损失
        if "contrastive_loss" in outputs:
            contrastive_loss = outputs["contrastive_loss"]
            losses["contrastive_loss"] = contrastive_loss
            if stage1_only:
                total_loss = contrastive_loss
            else:
                total_loss = total_loss + 0.5 * contrastive_loss

        # 辅助任务
        if self.use_multitask and not stage1_only:
            if "sentiment" in batch and "sentiment_logits" in outputs:
                sent_loss = self.ce_loss(outputs["sentiment_logits"], batch["sentiment"])
                precision_sent = torch.exp(-self.log_var_sent)
                total_loss = total_loss + self.task_weights["sentiment"] * (
                    precision_sent * sent_loss + self.log_var_sent
                )
                losses["sentiment_loss"] = sent_loss

            if "severity" in batch and "severity_logits" in outputs:
                sev_loss = self.ce_loss(outputs["severity_logits"], batch["severity"])
                precision_sev = torch.exp(-self.log_var_sev)
                total_loss = total_loss + self.task_weights["severity"] * (
                    precision_sev * sev_loss + self.log_var_sev
                )
                losses["severity_loss"] = sev_loss

        losses["total_loss"] = total_loss
        return losses


class FocalLoss(nn.Module):
    """
    Focal Loss: 缓解类别不平衡
    当数据集正负样本不完全平衡时使用
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, num_classes: int = 2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()
