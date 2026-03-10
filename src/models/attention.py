"""
Cross-Modal Attention (CMA) 模块
参照 MM-HSD (ACM MM 2025) 的设计:
- OCR文本作为 Query, 其余模态作为 Key/Value
- 多头注意力捕捉跨模态交互
- 动态门控融合不同语义层级
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossModalAttention(nn.Module):
    """
    单层跨模态注意力
    Query来自一个模态, Key/Value来自另一个模态
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query: (batch, dim) 或 (batch, seq_q, dim)
            key:   (batch, dim) 或 (batch, seq_k, dim)
            value: (batch, dim) 或 (batch, seq_k, dim)
        Returns:
            (batch, dim) 或 (batch, seq_q, dim)
        """
        # 处理1D输入 (无序列维度)
        squeeze = False
        if query.dim() == 2:
            query = query.unsqueeze(1)
            squeeze = True
        if key.dim() == 2:
            key = key.unsqueeze(1)
        if value.dim() == 2:
            value = value.unsqueeze(1)

        B, Sq, _ = query.shape
        _, Sk, _ = key.shape

        # 投影
        Q = self.q_proj(query).reshape(B, Sq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).reshape(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).reshape(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)

        # 注意力
        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ V).transpose(1, 2).reshape(B, Sq, self.dim)
        out = self.out_proj(out)

        # 残差连接
        out = self.norm(out + query)

        if squeeze:
            out = out.squeeze(1)

        return out


class OCRAwareCMA(nn.Module):
    """
    OCR-Aware Cross-Modal Attention 模块
    参照 MM-HSD 的核心发现: OCR文本作为 Query 最有效

    架构:
    1. OCR → Query, [Text, Visual, Audio] → Key/Value (主交互)
    2. Text ↔ Visual 双向CMA (辅助交互)
    3. 门控融合
    """

    def __init__(self, dim: int, num_heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers

        # OCR 作为 Query 的主CMA层
        self.ocr_to_others = nn.ModuleList([
            CrossModalAttention(dim, num_heads, dropout) for _ in range(num_layers)
        ])

        # Text ↔ Visual 双向CMA
        self.text_to_visual = nn.ModuleList([
            CrossModalAttention(dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.visual_to_text = nn.ModuleList([
            CrossModalAttention(dim, num_heads, dropout) for _ in range(num_layers)
        ])

        # Audio → Text CMA
        self.audio_to_text = nn.ModuleList([
            CrossModalAttention(dim, num_heads, dropout) for _ in range(num_layers)
        ])

        # 门控融合 (学习各交互的权重)
        self.gate = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.LayerNorm(dim),
            nn.Sigmoid(),
        )

        # 最终融合
        self.fusion = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, visual, audio, text, ocr):
        """
        Args: 每个输入形状 (batch, dim)
        Returns: cma_output (batch, dim), modality_weights (batch, 4)
        """
        # 拼接其余模态作为 key/value
        others = torch.stack([text, visual, audio], dim=1)  # (B, 3, dim)

        # 1. OCR 查询其他模态
        ocr_enhanced = ocr
        for layer in self.ocr_to_others:
            ocr_enhanced = layer(ocr_enhanced, others, others)

        # 2. Text ↔ Visual 双向
        text_enhanced = text
        visual_enhanced = visual
        for t2v, v2t in zip(self.text_to_visual, self.visual_to_text):
            text_enhanced = t2v(text_enhanced, visual, visual)
            visual_enhanced = v2t(visual_enhanced, text, text)

        # 3. Audio → Text
        audio_enhanced = audio
        for layer in self.audio_to_text:
            audio_enhanced = layer(audio_enhanced, text, text)

        # 4. 门控融合
        concat = torch.cat([ocr_enhanced, text_enhanced, visual_enhanced, audio_enhanced], dim=-1)
        gate_weights = self.gate(concat)  # (B, dim)

        fused = self.fusion(concat)
        output = fused * gate_weights

        return output
