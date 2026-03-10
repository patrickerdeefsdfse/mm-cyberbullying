"""
两阶段对比学习模块
参照 ImpliHateVid (ACL 2025):
- 第一阶段: 模态内对比 (同类样本拉近, 异类推远)
- 第二阶段: 跨模态对比 (同一样本的不同模态表示对齐)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveHead(nn.Module):
    """对比学习投影头: dim → contrastive_dim"""

    def __init__(self, input_dim: int, output_dim: int = 128):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.projector(x), dim=-1)


class SupConLoss(nn.Module):
    """
    监督对比损失 (Supervised Contrastive Loss)
    同一类别的样本作为正样本对, 不同类别的作为负样本对
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch, dim) L2 归一化的特征
            labels: (batch,) 类别标签
        """
        device = features.device
        batch_size = features.shape[0]

        if batch_size <= 1:
            return torch.tensor(0.0, device=device)

        # 相似度矩阵
        sim_matrix = torch.matmul(features, features.T) / self.temperature  # (B, B)

        # 标签掩码: 同类为正样本
        labels = labels.unsqueeze(1)
        mask = torch.eq(labels, labels.T).float().to(device)  # (B, B)

        # 去掉对角线 (自身)
        diag_mask = 1.0 - torch.eye(batch_size, device=device)
        mask = mask * diag_mask

        # 数值稳定
        logits_max, _ = sim_matrix.max(dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()

        # 计算 log softmax
        exp_logits = torch.exp(logits) * diag_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        # 正样本对的均值
        pos_count = mask.sum(dim=1)
        pos_count = torch.clamp(pos_count, min=1.0)
        mean_log_prob = (mask * log_prob).sum(dim=1) / pos_count

        loss = -mean_log_prob.mean()
        return loss


class CrossModalContrastiveLoss(nn.Module):
    """
    跨模态对比损失
    对同一样本的不同模态表示进行对齐
    类似于 CLIP 的 InfoNCE
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_a: (batch, dim) 模态A的L2归一化特征
            feat_b: (batch, dim) 模态B的L2归一化特征
        """
        batch_size = feat_a.shape[0]
        if batch_size <= 1:
            return torch.tensor(0.0, device=feat_a.device)

        # 相似度矩阵
        sim = torch.matmul(feat_a, feat_b.T) / self.temperature

        # 对角线是正样本对
        labels = torch.arange(batch_size, device=feat_a.device)

        # 双向对比
        loss_a2b = F.cross_entropy(sim, labels)
        loss_b2a = F.cross_entropy(sim.T, labels)

        return (loss_a2b + loss_b2a) / 2


class TwoStageContrastive(nn.Module):
    """
    两阶段对比学习

    Stage 1: 模态内监督对比
    - 各模态特征分别进行监督对比学习

    Stage 2: 跨模态对比对齐
    - 同一样本的不同模态表示拉近
    - 不同样本的模态表示推远
    """

    def __init__(self, dim: int, contrastive_dim: int = 128, temperature: float = 0.07):
        super().__init__()
        # 各模态的对比投影头
        self.visual_head = ContrastiveHead(dim, contrastive_dim)
        self.audio_head = ContrastiveHead(dim, contrastive_dim)
        self.text_head = ContrastiveHead(dim, contrastive_dim)
        self.ocr_head = ContrastiveHead(dim, contrastive_dim)

        # 损失函数
        self.supcon_loss = SupConLoss(temperature)
        self.crossmodal_loss = CrossModalContrastiveLoss(temperature)

    def stage1_loss(self, visual, audio, text, ocr, labels):
        """
        第一阶段: 模态内监督对比
        各模态独立进行对比学习
        """
        v_proj = self.visual_head(visual)
        a_proj = self.audio_head(audio)
        t_proj = self.text_head(text)
        o_proj = self.ocr_head(ocr)

        loss_v = self.supcon_loss(v_proj, labels)
        loss_a = self.supcon_loss(a_proj, labels)
        loss_t = self.supcon_loss(t_proj, labels)
        loss_o = self.supcon_loss(o_proj, labels)

        return (loss_v + loss_a + loss_t + loss_o) / 4

    def stage2_loss(self, visual, audio, text, ocr, labels):
        """
        第二阶段: 跨模态对比 + 监督对比
        不同模态的同一样本表示对齐
        """
        v_proj = self.visual_head(visual)
        a_proj = self.audio_head(audio)
        t_proj = self.text_head(text)
        o_proj = self.ocr_head(ocr)

        # 跨模态对齐
        cross_vt = self.crossmodal_loss(v_proj, t_proj)
        cross_ta = self.crossmodal_loss(t_proj, a_proj)
        cross_to = self.crossmodal_loss(t_proj, o_proj)

        # 拼接所有模态特征做监督对比
        fused = (v_proj + a_proj + t_proj + o_proj) / 4
        supcon = self.supcon_loss(fused, labels)

        return (cross_vt + cross_ta + cross_to) / 3 + supcon
