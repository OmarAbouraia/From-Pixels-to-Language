"""Captioning model: the frozen shared ``VisualEncoder`` plus one trainable decoder."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.visual_encoder import VisualEncoder

from .decoder import DECODERS
from .vocabulary import END_ID, START_ID

# Which encoder output each decoder reads.
FEATURE_TYPES = {"show_tell": "pooled", "attention": "spatial", "transformer": "spatial"}
MODEL_KEYS = (
    "decoder",
    "embed_dim",
    "hidden_dim",
    "attention_dim",
    "d_model",
    "num_heads",
    "num_layers",
    "dim_feedforward",
    "max_len",
    "dropout",
    "transformer_dropout",
)
FEATURE_DIM = 512  # ResNet18 layer4 channels = pooled size


class CaptioningModel(nn.Module):
    """Frozen encoder -> features -> decoder.

    The encoder is frozen with ``VisualEncoder.freeze()``, kept in eval mode
    even when ``model.train()`` is called, and run under ``torch.no_grad()``,
    so only decoder parameters are trained.
    """

    def __init__(self, encoder: VisualEncoder, decoder: nn.Module, feature_type: str):
        super().__init__()
        if feature_type not in ("pooled", "spatial"):
            raise ValueError(f"feature_type must be 'pooled' or 'spatial', got {feature_type!r}")
        self.encoder = encoder
        self.encoder.freeze()
        self.encoder.eval()
        self.decoder = decoder
        self.feature_type = feature_type

    def train(self, mode: bool = True) -> "CaptioningModel":
        super().train(mode)
        self.encoder.eval()  # BatchNorm statistics and dropout of the encoder never change
        return self

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """``pooled`` ``[B, 512]`` or ``layer4`` as ``[B, 49, 512]``, without gradients."""
        with torch.no_grad():
            features = self.encoder(images)
        if self.feature_type == "pooled":
            return features["pooled"]
        return features["layer4"].flatten(2).transpose(1, 2)

    def forward(self, images: torch.Tensor, captions_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Teacher forcing. Returns ``(logits [B, T, V], alphas [B, T, 49] or None)``."""
        output = self.decoder(self.extract_features(images), captions_in)
        if isinstance(output, tuple):
            return output
        return output, None

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_len: int = 40,
        start_id: int = START_ID,
        end_id: int = END_ID,
        beam_size: int = 1,
        length_penalty: float = 0.0,
    ) -> list[list[int]]:
        return self.decoder.generate(
            self.extract_features(images), max_len=max_len, start_id=start_id, end_id=end_id,
            beam_size=beam_size, length_penalty=length_penalty,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.decoder.parameters() if p.requires_grad]


def build_captioning_model(
    config: Mapping[str, Any],
    vocab_size: int,
    checkpoint_path: str | Path | None,
) -> CaptioningModel:
    """Build a captioning model using the selected decoder configuration.

    Supported decoders:
        - show_tell: Pooled visual features with an LSTM decoder.
        - attention: Spatial visual features with an attention-based LSTM.
        - transformer: Spatial visual features with a Transformer decoder.

    Args:
        config: Decoder name and architecture-specific hyperparameters.
        vocab_size: Size of the caption vocabulary.
        checkpoint_path: Pretrained visual encoder checkpoint.
            None initializes a random encoder (tests only).
    """
    name = config.get("decoder")

    if name not in DECODERS:
        raise ValueError(
            f"decoder must be one of {sorted(DECODERS)}, got {name!r}"
        )

    options = {
        "vocab_size": vocab_size,
        "feature_dim": FEATURE_DIM,
    }

    if name == "show_tell":
        options.update({
            "embed_dim": int(config.get("embed_dim", 256)),
            "hidden_dim": int(config.get("hidden_dim", 512)),
            "dropout": float(config.get("dropout", 0.5)),
        })

    elif name == "attention":
        options.update({
            "embed_dim": int(config.get("embed_dim", 256)),
            "hidden_dim": int(config.get("hidden_dim", 512)),
            "attention_dim": int(config.get("attention_dim", 256)),
            "dropout": float(config.get("dropout", 0.5)),
        })

    elif name == "transformer":
        options.update({
            "d_model": int(config.get("d_model", 512)),
            "num_heads": int(config.get("num_heads", 8)),
            "num_layers": int(config.get("num_layers", 3)),
            "dim_feedforward": int(config.get("dim_feedforward", 2048)),
            "max_len": int(config.get("max_len", 40)),
            "dropout": float(config.get("transformer_dropout", 0.1)),
        })

    decoder = DECODERS[name](**options)
    encoder = VisualEncoder(checkpoint_path=checkpoint_path)

    return CaptioningModel(encoder, decoder, FEATURE_TYPES[name])
