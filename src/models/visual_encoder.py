from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet18


class VisualEncoder(nn.Module):
    """
    ResNet18-based visual encoder for Milestone 2.

    Loads the trained ResNet18 backbone from Milestone 1
    and extracts multi-scale visual features.

    Supported inputs:
        - RGB images: [B, 3, H, W]
        - Grayscale images: [B, 1, H, W]

    Input images are expected to be float tensors in [0, 1].

    ImageNet normalization is applied internally.
    """

    def __init__(self, checkpoint_path=None):
        super().__init__()

        # Build ResNet18 without downloading ImageNet weights.
        self.backbone = resnet18(weights=None)

        # Remove the 200-class classification head.
        self.backbone.fc = nn.Identity()

        # Load the trained Milestone 1 checkpoint if provided.
        if checkpoint_path is not None:
            self.load_m1_checkpoint(checkpoint_path)

        # ImageNet normalization parameters.
        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

        self._is_frozen = False

    def load_m1_checkpoint(self, checkpoint_path):
        """
        Load the trained ResNet18 backbone from Milestone 1.

        The 200-class classification head is discarded.
        """

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        # Support both checkpoint dictionaries and raw state dictionaries.
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Handle checkpoints saved using DataParallel.
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

        # Discard the old classification head.
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if not key.startswith("fc.")
        }

        # Load all remaining backbone parameters strictly.
        self.backbone.load_state_dict(
            state_dict,
            strict=True,
        )

    def _prepare_input(self, images):
        """
        Prepare RGB or grayscale images for ResNet18.
        """

        if not isinstance(images, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if images.ndim != 4:
            raise ValueError(
                "Expected input shape [B, C, H, W]."
            )

        if images.shape[1] == 1:
            # Convert grayscale to 3-channel input.
            images = images.repeat(1, 3, 1, 1)

        elif images.shape[1] != 3:
            raise ValueError(
                "Input must have either 1 or 3 channels."
            )

        # Apply ImageNet normalization.
        images = (images - self.mean) / self.std

        return images

    def forward_features(self, images):
        """
        Extract multi-scale features from the ResNet18 backbone.

        Returns:
            Dictionary containing:
                stem:   [B, 64, 112, 112]
                layer1: [B, 64, 56, 56]
                layer2: [B, 128, 28, 28]
                layer3: [B, 256, 14, 14]
                layer4: [B, 512, 7, 7]
                pooled: [B, 512]
        """

        images = self._prepare_input(images)

        # Initial convolution block.
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        stem = self.backbone.relu(x)

        # ResNet18 residual layers.
        x = self.backbone.maxpool(stem)

        layer1 = self.backbone.layer1(x)
        layer2 = self.backbone.layer2(layer1)
        layer3 = self.backbone.layer3(layer2)
        layer4 = self.backbone.layer4(layer3)

        # Global average pooling.
        pooled = self.backbone.avgpool(layer4)
        pooled = torch.flatten(pooled, 1)

        return {
            "stem": stem,
            "layer1": layer1,
            "layer2": layer2,
            "layer3": layer3,
            "layer4": layer4,
            "pooled": pooled,
        }

    def forward(self, images):
        """
        Forward pass returning all visual features.
        """

        return self.forward_features(images)

    def forward_global(self, images):
        """
        Return only the global visual representation.
        """

        return self.forward_features(images)["pooled"]

    def freeze(self):
        """
        Freeze encoder parameters and BatchNorm statistics.
        """

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        self._is_frozen = True
        self.backbone.eval()

    def unfreeze(self):
        """
        Unfreeze encoder parameters for fine-tuning.
        """

        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

        self._is_frozen = False
        self.backbone.train(self.training)

    def train(self, mode=True):
        """
        Override train() to keep BatchNorm frozen when necessary.
        """

        super().train(mode)

        if self._is_frozen:
            self.backbone.eval()

        return self