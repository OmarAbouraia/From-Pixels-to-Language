"""U-Net-style colorization model built on the shared Milestone 1 encoder.

Owner: Hossam. Contract: ``docs/Milestone_2/interface_contracts.md`` section 3.

Input / output::

    model(grayscale)   grayscale: [B, 1, H, W] float32 in [0, 1]
                       returns:   [B, 3, H, W] float32 in [0, 1]  (RGB)

Architecture (sizes for H = W = 224)::

    grayscale [B,1,224,224]
        |
    VisualEncoder (fine-tuned ResNet18 from M1; repeats gray to 3 ch and
        |          applies ImageNet normalization internally)
        |-- stem   [B, 64,112,112] -------------------------------+
        |-- layer1 [B, 64, 56, 56] ----------------------+        |
        |-- layer2 [B,128, 28, 28] --------------+       |        |
        |-- layer3 [B,256, 14, 14] ------+       |       |        |
        |-- layer4 [B,512,  7,  7]       |       |       |        |
                 |                       |       |       |        |
             UpBlock  x2, concat --------+       |       |        |
             [B,256,14,14]                       |       |        |
             UpBlock  x2, concat ----------------+       |        |
             [B,128,28,28]                               |        |
             UpBlock  x2, concat ------------------------+        |
             [B, 64,56,56]                                        |
             UpBlock  x2, concat ---------------------------------+
             [B, 64,112,112]
             upsample x2 to input size [B,64,224,224]
             (+ concat the grayscale input itself, see ``input_skip``)
             3x3 conv refine -> 1x1 conv -> sigmoid
             [B,3,224,224]

The encoder is the shared ``src.models.visual_encoder.VisualEncoder``; it is
not reimplemented here. Use :meth:`ColorizationModel.freeze_encoder` /
:meth:`ColorizationModel.unfreeze_encoder` (which call ``encoder.freeze()`` /
``encoder.unfreeze()``) for the frozen vs fine-tuned experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.visual_encoder import VisualEncoder

DEFAULT_ENCODER_CHECKPOINT = "checkpoints/finetuning_best_model.pth"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Encoder feature channels for ResNet18, deepest first.
ENCODER_CHANNELS = {"layer4": 512, "layer3": 256, "layer2": 128, "layer1": 64, "stem": 64}


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


class ConvBlock(nn.Sequential):
    """Two ``3x3 conv -> BatchNorm -> ReLU`` layers."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    """Upsample to the skip's size, concatenate the skip, then refine.

    Bilinear upsampling + conv is used instead of transposed convolutions to
    avoid checkerboard artifacts in the output colours.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ColorizationDecoder(nn.Module):
    """Decoder from the encoder's multi-scale features to an RGB image.

    Args:
        decoder_channels: Output channels of the four UpBlocks
            (after layer3, layer2, layer1, stem skips).
        final_channels: Channels of the full-resolution refinement block.
        input_skip: Concatenate the grayscale input at full resolution before
            the output head. The input carries the exact luminance and the
            fine edges that the stride-2 stem has already lost, so the decoder
            only has to learn the colour. Set ``False`` for the plain
            "upsample -> 1x1 conv -> sigmoid" head.
    """

    def __init__(
        self,
        decoder_channels: tuple[int, int, int, int] = (256, 128, 64, 64),
        final_channels: int = 32,
        input_skip: bool = True,
    ) -> None:
        super().__init__()
        if len(decoder_channels) != 4:
            raise ValueError("decoder_channels must have 4 entries.")
        c3, c2, c1, c0 = decoder_channels
        self.input_skip = input_skip

        self.up3 = UpBlock(ENCODER_CHANNELS["layer4"], ENCODER_CHANNELS["layer3"], c3)
        self.up2 = UpBlock(c3, ENCODER_CHANNELS["layer2"], c2)
        self.up1 = UpBlock(c2, ENCODER_CHANNELS["layer1"], c1)
        self.up0 = UpBlock(c1, ENCODER_CHANNELS["stem"], c0)

        if input_skip:
            self.refine = ConvBlock(c0 + 1, final_channels)
            head_in = final_channels
        else:
            self.refine = nn.Identity()
            head_in = c0
        self.head = nn.Conv2d(head_in, 3, kernel_size=1)

    def forward(self, features: dict[str, torch.Tensor], grayscale: torch.Tensor) -> torch.Tensor:
        x = self.up3(features["layer4"], features["layer3"])
        x = self.up2(x, features["layer2"])
        x = self.up1(x, features["layer1"])
        x = self.up0(x, features["stem"])
        x = F.interpolate(x, size=grayscale.shape[-2:], mode="bilinear", align_corners=False)
        if self.input_skip:
            x = self.refine(torch.cat([x, grayscale], dim=1))
        return torch.sigmoid(self.head(x))


class ColorizationModel(nn.Module):
    """Shared ``VisualEncoder`` + :class:`ColorizationDecoder`.

    Args:
        checkpoint_path: M1 fine-tuned ResNet18 checkpoint passed to
            ``VisualEncoder``. Relative paths resolve against the project root.
            ``None`` builds a randomly initialised encoder (tests only).
        freeze_encoder: Start with the encoder frozen (Experiment A).
        decoder_channels, final_channels, input_skip: See
            :class:`ColorizationDecoder`.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = DEFAULT_ENCODER_CHECKPOINT,
        freeze_encoder: bool = True,
        decoder_channels: tuple[int, int, int, int] = (256, 128, 64, 64),
        final_channels: int = 32,
        input_skip: bool = True,
    ) -> None:
        super().__init__()
        if checkpoint_path is not None:
            checkpoint_path = _resolve_path(checkpoint_path)
        self.encoder = VisualEncoder(checkpoint_path=checkpoint_path)
        self.decoder = ColorizationDecoder(
            decoder_channels=tuple(decoder_channels),
            final_channels=final_channels,
            input_skip=input_skip,
        )
        self.config = {
            "decoder_channels": list(decoder_channels),
            "final_channels": final_channels,
            "input_skip": input_skip,
        }
        if freeze_encoder:
            self.freeze_encoder()
        else:
            self.unfreeze_encoder()

    # -- encoder mode -------------------------------------------------------

    def freeze_encoder(self) -> None:
        """Freeze encoder weights and BatchNorm statistics (``encoder.freeze()``)."""
        self.encoder.freeze()

    def unfreeze_encoder(self) -> None:
        """Make the encoder trainable (``encoder.unfreeze()``)."""
        self.encoder.unfreeze()

    @property
    def encoder_frozen(self) -> bool:
        return bool(self.encoder._is_frozen)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Trainable parameters split into ``encoder`` and ``decoder``."""
        return {
            "encoder": [p for p in self.encoder.parameters() if p.requires_grad],
            "decoder": [p for p in self.decoder.parameters() if p.requires_grad],
        }

    # -- forward ------------------------------------------------------------

    def forward(self, grayscale: torch.Tensor) -> torch.Tensor:
        """``[B, 1, H, W]`` grayscale in ``[0, 1]`` -> ``[B, 3, H, W]`` RGB in ``[0, 1]``."""
        if grayscale.ndim != 4 or grayscale.shape[1] != 1:
            raise ValueError(f"Expected grayscale input [B, 1, H, W], got {list(grayscale.shape)}.")
        if self.encoder_frozen:
            # No graph through a frozen encoder: saves memory and time.
            with torch.no_grad():
                features = self.encoder(grayscale)
        else:
            features = self.encoder(grayscale)
        return self.decoder(features, grayscale)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def load_colorization_model(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ColorizationModel, dict[str, Any]]:
    """Rebuild a model from a checkpoint saved by ``src.colorization.train``.

    The full state dict (encoder + decoder) is in the checkpoint, so the M1
    encoder checkpoint is not needed here. Returns ``(model in eval mode,
    checkpoint dict)``.
    """
    checkpoint = torch.load(_resolve_path(path), map_location="cpu", weights_only=False)
    model_config = checkpoint.get("model_config", {})
    model = ColorizationModel(checkpoint_path=None, freeze_encoder=False, **model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint
