import torch

from src.transfer_learning.model import create_resnet18


def test_feature_extraction_freezes_backbone():
    model = create_resnet18(
        mode="feature_extraction",
        pretrained=False,
    )

    trainable_parameters = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    assert trainable_parameters == {
        "fc.weight",
        "fc.bias",
    }


def test_fine_tuning_unfreezes_all_parameters():
    model = create_resnet18(
        mode="fine_tuning",
        pretrained=False,
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    total_parameters = list(model.parameters())

    assert len(trainable_parameters) == len(total_parameters)


def test_model_output_shape():
    model = create_resnet18(
        mode="feature_extraction",
        pretrained=False,
    )

    model.eval()

    dummy_input = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (2, 200)