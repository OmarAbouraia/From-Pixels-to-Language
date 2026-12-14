import torch
import pytest

from torchvision.models import resnet18

from src.models.visual_encoder import VisualEncoder


@pytest.fixture
def encoder():
    return VisualEncoder()


# --------------------------------------------------
# Input Tests
# --------------------------------------------------

def test_rgb_input(encoder):
    encoder.eval()

    images = torch.rand(1, 3, 224, 224)

    with torch.no_grad():
        features = encoder(images)

    assert features["pooled"].shape == (1, 512)


def test_grayscale_input(encoder):
    encoder.eval()

    images = torch.rand(1, 1, 224, 224)

    with torch.no_grad():
        features = encoder(images)

    assert features["pooled"].shape == (1, 512)


def test_invalid_input_channels(encoder):
    images = torch.rand(1, 2, 224, 224)

    with pytest.raises(ValueError):
        encoder(images)


def test_invalid_input_dimensions(encoder):
    images = torch.rand(3, 224, 224)

    with pytest.raises(ValueError):
        encoder(images)


# --------------------------------------------------
# Feature Shape Tests
# --------------------------------------------------

def test_feature_shapes(encoder):
    encoder.eval()

    images = torch.rand(2, 3, 224, 224)

    with torch.no_grad():
        features = encoder(images)

    assert features["stem"].shape == (2, 64, 112, 112)
    assert features["layer1"].shape == (2, 64, 56, 56)
    assert features["layer2"].shape == (2, 128, 28, 28)
    assert features["layer3"].shape == (2, 256, 14, 14)
    assert features["layer4"].shape == (2, 512, 7, 7)
    assert features["pooled"].shape == (2, 512)


def test_forward_global(encoder):
    encoder.eval()

    images = torch.rand(2, 3, 224, 224)

    with torch.no_grad():
        features = encoder.forward_global(images)

    assert features.shape == (2, 512)


# --------------------------------------------------
# Checkpoint Loading Tests
# --------------------------------------------------

def test_load_m1_checkpoint(tmp_path):
    # Create a temporary ResNet18 checkpoint.
    original_model = resnet18(weights=None)

    checkpoint_path = tmp_path / "fake_m1_checkpoint.pth"

    torch.save(
        {
            "epoch": 10,
            "model_state_dict": original_model.state_dict(),
        },
        checkpoint_path,
    )

    # Load it using VisualEncoder.
    encoder = VisualEncoder(checkpoint_path=checkpoint_path)

    # Verify that backbone weights were loaded.
    assert torch.equal(
        encoder.backbone.conv1.weight,
        original_model.conv1.weight,
    )

    # Verify that the classification head was removed.
    assert isinstance(
        encoder.backbone.fc,
        torch.nn.Identity,
    )


def test_missing_checkpoint_raises_error(tmp_path):
    checkpoint_path = tmp_path / "missing.pth"

    with pytest.raises(FileNotFoundError):
        VisualEncoder(checkpoint_path=checkpoint_path)


# --------------------------------------------------
# Freeze / Unfreeze Tests
# --------------------------------------------------

def test_freeze_encoder(encoder):
    encoder.freeze()

    trainable_parameters = [
        parameter
        for parameter in encoder.backbone.parameters()
        if parameter.requires_grad
    ]

    assert len(trainable_parameters) == 0
    assert encoder.backbone.training is False


def test_unfreeze_encoder(encoder):
    encoder.freeze()
    encoder.unfreeze()

    trainable_parameters = [
        parameter
        for parameter in encoder.backbone.parameters()
        if parameter.requires_grad
    ]

    total_parameters = list(encoder.backbone.parameters())

    assert len(trainable_parameters) == len(total_parameters)


# --------------------------------------------------
# BatchNorm Tests
# --------------------------------------------------

def test_batchnorm_stays_frozen():
    encoder = VisualEncoder()

    encoder.freeze()
    encoder.train()

    for module in encoder.backbone.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            assert module.training is False


def test_batchnorm_running_statistics_do_not_change():
    encoder = VisualEncoder()

    encoder.freeze()
    encoder.train()

    bn_layer = encoder.backbone.bn1

    original_mean = bn_layer.running_mean.clone()
    original_var = bn_layer.running_var.clone()

    images = torch.rand(2, 3, 224, 224)

    encoder(images)

    assert torch.equal(
        bn_layer.running_mean,
        original_mean,
    )

    assert torch.equal(
        bn_layer.running_var,
        original_var,
    )