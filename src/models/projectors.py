"""
模态投影层
将各模态的768维预提取特征投影到统一的低维空间
"""
import torch
import torch.nn as nn


class ModalityProjector(nn.Module):
    """
    单模态投影层: 768 → projection_dim
    包含: Linear → LayerNorm → GELU → Dropout → Linear
    """

    def __init__(self, input_dim: int = 768, projection_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)


class MultiModalProjectors(nn.Module):
    """
    四模态投影层集合
    分别对 visual / audio / text / ocr 进行投影
    """

    def __init__(self, input_dim: int = 768, projection_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.visual_proj = ModalityProjector(input_dim, projection_dim, dropout)
        self.audio_proj = ModalityProjector(input_dim, projection_dim, dropout)
        self.text_proj = ModalityProjector(input_dim, projection_dim, dropout)
        self.ocr_proj = ModalityProjector(input_dim, projection_dim, dropout)
        # 片段级投影 (用于时序建模)
        self.segment_proj = ModalityProjector(input_dim, projection_dim, dropout)

    def forward(self, visual, audio, text, ocr, segments=None):
        v = self.visual_proj(visual)
        a = self.audio_proj(audio)
        t = self.text_proj(text)
        o = self.ocr_proj(ocr)

        s = None
        if segments is not None:
            # segments: (batch, num_segments, 768) → (batch, num_segments, proj_dim)
            batch_size, num_seg, feat_dim = segments.shape
            s = self.segment_proj(segments.reshape(-1, feat_dim))
            s = s.reshape(batch_size, num_seg, -1)

        return v, a, t, o, s
