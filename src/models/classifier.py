"""
完整多模态分类器
组合: 投影层 + 对比学习 + CMA + 时序建模 + 多任务分类头

支持三种训练阶段:
1. baseline: Late Fusion (简单拼接 + MLP)
2. contrastive: 加两阶段对比学习
3. full: 加 CMA + 时序建模 (完整模型)
"""
import torch
import torch.nn as nn
from .projectors import MultiModalProjectors
from .attention import OCRAwareCMA
from .temporal import build_temporal_module
from .contrastive import TwoStageContrastive


class MultiTaskHead(nn.Module):
    """多任务分类头"""

    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        num_classes = config["dataset"]["num_classes"]
        dropout = config["model"]["dropout"]
        multitask = config["model"]["multitask"]

        # 主任务: 分类
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_classes),
        )

        # 辅助任务
        self.use_multitask = multitask["enabled"]
        if self.use_multitask:
            sent_classes = multitask["tasks"]["sentiment"]["num_classes"]
            sev_classes = multitask["tasks"]["severity"]["num_classes"]

            self.sentiment_head = nn.Sequential(
                nn.Linear(input_dim, input_dim // 4),
                nn.ReLU(),
                nn.Linear(input_dim // 4, sent_classes),
            )
            self.severity_head = nn.Sequential(
                nn.Linear(input_dim, input_dim // 4),
                nn.ReLU(),
                nn.Linear(input_dim // 4, sev_classes),
            )

    def forward(self, features):
        outputs = {"logits": self.classifier(features)}

        if self.use_multitask:
            outputs["sentiment_logits"] = self.sentiment_head(features)
            outputs["severity_logits"] = self.severity_head(features)

        return outputs


class MultiModalClassifier(nn.Module):
    """
    完整的多模态有害内容分类器

    架构:
    1. MultiModalProjectors: 各模态 768→256 投影
    2. TwoStageContrastive: 对比学习对齐 (可选)
    3. OCRAwareCMA: 跨模态注意力融合
    4. TemporalAttention/InstanceGNN: 片段级时序建模
    5. MultiTaskHead: 多任务分类
    """

    def __init__(self, config: dict, phase: str = "full"):
        super().__init__()
        self.config = config
        self.phase = phase
        self.contrastive_stage = "disabled"

        input_dim = 768
        proj_dim = config["model"]["projection_dim"]
        dropout = config["model"]["dropout"]

        # === 1. 模态投影 ===
        self.projectors = MultiModalProjectors(input_dim, proj_dim, dropout)

        # === 2. 对比学习 (Phase 2+) ===
        self.use_contrastive = config["model"]["contrastive"]["enabled"] and phase in ["contrastive", "full"]
        if self.use_contrastive:
            contrastive_dim = config["model"]["contrastive"]["projection_dim"]
            temperature = config["model"]["contrastive"]["temperature"]
            self.contrastive = TwoStageContrastive(proj_dim, contrastive_dim, temperature)
            self.contrastive_stage = "stage1" if phase == "contrastive" else "stage2"

        # === 3. Cross-Modal Attention (Phase 3: full) ===
        self.use_cma = (phase == "full")
        if self.use_cma:
            cma_config = config["model"]["cma"]
            self.cma = OCRAwareCMA(
                dim=proj_dim,
                num_heads=cma_config["num_heads"],
                num_layers=cma_config["num_layers"],
                dropout=dropout,
            )

        # === 4. 时序建模 (Phase 3: full) ===
        self.use_temporal = (phase == "full")
        if self.use_temporal:
            self.temporal = build_temporal_module(config)

        # === 5. 融合层 ===
        if phase == "baseline":
            fusion_input_dim = proj_dim * 4  # 四模态拼接
        elif phase == "contrastive":
            fusion_input_dim = proj_dim * 4
        else:  # full
            fusion_input_dim = proj_dim * 2  # CMA输出 + 时序输出

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # === 6. 多任务分类头 ===
        self.head = MultiTaskHead(proj_dim, config)

    def set_contrastive_stage(self, stage: str):
        """切换对比学习阶段。baseline/full 以外只有 contrastive 需要动态切换。"""
        if not self.use_contrastive:
            self.contrastive_stage = "disabled"
            return
        if stage not in {"stage1", "stage2"}:
            raise ValueError(f"Unknown contrastive stage: {stage}")
        self.contrastive_stage = stage

    def forward(self, batch: dict) -> dict:
        """
        Args:
            batch: dict with keys: visual, audio, text, ocr, segments, label
        Returns:
            dict with keys: logits, (sentiment_logits), (severity_logits),
                            (contrastive_loss), (importance_weights)
        """
        visual = batch["visual"]    # (B, 768)
        audio = batch["audio"]      # (B, 768)
        text = batch["text"]        # (B, 768)
        ocr = batch["ocr"]          # (B, 768)
        segments = batch["segments"]  # (B, num_seg, 768)

        # 1. 投影
        v, a, t, o, s = self.projectors(visual, audio, text, ocr, segments)

        outputs = {}

        # 2. 对比学习 (训练时计算损失)
        if self.use_contrastive and self.training:
            labels = batch["label"]
            if self.contrastive_stage == "stage1":
                outputs["contrastive_loss"] = self.contrastive.stage1_loss(v, a, t, o, labels)
            else:
                outputs["contrastive_loss"] = self.contrastive.stage2_loss(v, a, t, o, labels)

        # 3. 融合
        if self.phase == "baseline" or self.phase == "contrastive":
            # Late Fusion: 简单拼接
            fused = torch.cat([v, a, t, o], dim=-1)  # (B, proj_dim*4)
        else:
            # Full: CMA + 时序建模
            cma_out = self.cma(v, a, t, o)  # (B, proj_dim)

            temporal_out, importance_weights = self.temporal(s)  # (B, proj_dim)
            outputs["importance_weights"] = importance_weights

            fused = torch.cat([cma_out, temporal_out], dim=-1)  # (B, proj_dim*2)

        fused = self.fusion(fused)  # (B, proj_dim)

        # 4. 分类
        head_outputs = self.head(fused)
        outputs.update(head_outputs)

        return outputs


def build_model(config: dict, phase: str = "full") -> MultiModalClassifier:
    """构建模型"""
    model = MultiModalClassifier(config, phase)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Phase: {phase}, Trainable params: {num_params:,}")
    return model
