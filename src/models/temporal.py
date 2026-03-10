"""
片段级时序建模模块
参照 MultiHateGNN (BMVC 2025):
- 将视频分成多个片段 (instances)
- 学习实例重要性权重, 突出仇恨内容密集的片段
- 加权聚合得到视频级表示

提供两种实现:
1. TemporalAttention: 轻量注意力池化 (默认, 不需要 torch_geometric)
2. InstanceGNN: 图神经网络版本 (需要 torch_geometric, 可选)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TemporalAttention(nn.Module):
    """
    时序注意力池化
    对片段特征序列执行自注意力, 学习每个片段的重要性权重
    最后加权聚合为视频级表示

    这是 MultiHateGNN 权重图思想的轻量级实现,
    不需要 torch_geometric, 在任何环境都能跑
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        # 自注意力层
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

        # 重要性评分 (学习每个片段的权重)
        self.importance_scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, segments: torch.Tensor) -> tuple:
        """
        Args:
            segments: (batch, num_segments, dim)
        Returns:
            video_repr: (batch, dim) 加权聚合的视频级表示
            importance_weights: (batch, num_segments) 各片段的重要性权重
        """
        # 自注意力建模片段间关系
        attended, _ = self.self_attn(segments, segments, segments)
        segments = self.norm1(attended + segments)

        # FFN
        ffn_out = self.ffn(segments)
        segments = self.norm2(ffn_out + segments)

        # 计算重要性权重
        scores = self.importance_scorer(segments).squeeze(-1)  # (B, num_seg)
        importance_weights = F.softmax(scores, dim=-1)

        # 加权聚合
        video_repr = torch.bmm(
            importance_weights.unsqueeze(1), segments
        ).squeeze(1)  # (B, dim)

        return video_repr, importance_weights


class InstanceGNN(nn.Module):
    """
    MultiHateGNN 风格的实例级图建模
    使用简单的 GAT-like 注意力实现, 不依赖 torch_geometric

    架构:
    1. 实例图: 对片段分组, 组内建图提取实例特征
    2. 权重图: 全局建图学习实例重要性
    3. 加权聚合
    """

    def __init__(self, dim: int, num_instances: int = 5, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_instances = num_instances

        # 实例内注意力 (共享)
        self.instance_attn = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads=4, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.instance_norms = nn.ModuleList([
            nn.LayerNorm(dim) for _ in range(num_layers)
        ])

        # 权重图: 实例间注意力
        self.weight_attn = nn.MultiheadAttention(
            dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.weight_norm = nn.LayerNorm(dim)

        # 重要性评分
        self.importance_scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, segments: torch.Tensor) -> tuple:
        """
        Args:
            segments: (batch, num_segments, dim)
        Returns:
            video_repr: (batch, dim)
            importance_weights: (batch, num_instances)
        """
        B, N, D = segments.shape
        K = self.num_instances
        segs_per_instance = N // K

        # 1. 将片段分成 K 个实例
        # 如果 N 不能被 K 整除, 截断
        segments = segments[:, :K * segs_per_instance, :]
        instances = segments.reshape(B * K, segs_per_instance, D)

        # 2. 实例图: 组内自注意力
        for attn, norm in zip(self.instance_attn, self.instance_norms):
            out, _ = attn(instances, instances, instances)
            instances = norm(out + instances)

        # 实例特征: 组内平均
        instance_features = instances.mean(dim=1)  # (B*K, D)
        instance_features = instance_features.reshape(B, K, D)

        # 3. 权重图: 实例间注意力
        weighted, _ = self.weight_attn(instance_features, instance_features, instance_features)
        weighted = self.weight_norm(weighted + instance_features)

        # 4. 重要性权重
        scores = self.importance_scorer(weighted).squeeze(-1)  # (B, K)
        importance_weights = F.softmax(scores, dim=-1)

        # 5. 加权聚合
        video_repr = torch.bmm(
            importance_weights.unsqueeze(1), instance_features
        ).squeeze(1)

        return video_repr, importance_weights


def build_temporal_module(config: dict) -> nn.Module:
    """根据配置构建时序建模模块"""
    method = config["model"]["temporal"]["method"]
    dim = config["model"]["projection_dim"]
    dropout = config["model"]["dropout"]

    if method == "attention":
        num_heads = config["model"]["temporal"]["attention"]["num_heads"]
        return TemporalAttention(dim, num_heads, dropout)
    elif method == "gnn":
        num_instances = config["preprocessing"]["num_instances"]
        num_layers = config["model"]["temporal"]["gnn"]["num_layers"]
        return InstanceGNN(dim, num_instances, num_layers, dropout)
    else:
        raise ValueError(f"Unknown temporal method: {method}")
