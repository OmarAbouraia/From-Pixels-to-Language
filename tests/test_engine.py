import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.transfer_learning.engine import (
    train_one_epoch,
    validate_one_epoch,
)


class DummyDataset(Dataset):
    """Small synthetic dataset for testing the training engine."""

    def __init__(self, size=100):
        self.images = torch.randn(size, 3)
        self.labels = torch.randint(0, 200, (size,))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return {
            "image": self.images[index],
            "label": self.labels[index],
        }


class DummyModel(nn.Module):
    """Lightweight model with a backbone and classification head."""

    def __init__(self):
        super().__init__()

        self.backbone = nn.Linear(3, 16)
        self.fc = nn.Linear(16, 200)

    def forward(self, x):
        features = self.backbone(x)
        return self.fc(features)


def create_test_components():
    device = torch.device("cpu")

    dataset = DummyDataset(size=100)
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
    )

    model = DummyModel()
    criterion = nn.CrossEntropyLoss()

    return model, dataloader, criterion, device


def test_feature_extraction_training():
    model, dataloader, criterion, device = create_test_components()

    # Freeze backbone.
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001,
    )

    train_results = train_one_epoch(
        model,
        dataloader,
        criterion,
        optimizer,
        device,
        mode="feature_extraction",
    )

    val_results = validate_one_epoch(
        model,
        dataloader,
        criterion,
        device,
    )

    assert train_results is not None
    assert val_results is not None

    assert all(
        not p.requires_grad
        for p in model.backbone.parameters()
    )


def test_fine_tuning_training():
    model, dataloader, criterion, device = create_test_components()

    # Unfreeze all parameters.
    for parameter in model.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    train_results = train_one_epoch(
        model,
        dataloader,
        criterion,
        optimizer,
        device,
        mode="fine_tuning",
    )

    assert train_results is not None

    assert all(
        p.requires_grad
        for p in model.parameters()
    )