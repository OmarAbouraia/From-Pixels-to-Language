import torch

from src.transfer_learning.data import create_transfer_learning_loaders


def test_transfer_learning_dataloaders():
    train_loader, val_loader = create_transfer_learning_loaders(
        batch_size=32,
        num_workers=0,
    )

    # Check dataset sizes.
    assert len(train_loader.dataset) == 4795
    assert len(val_loader.dataset) == 1198

    # Inspect training batch.
    train_batch = next(iter(train_loader))

    images = train_batch["image"]
    labels = train_batch["label"]

    assert images.shape == (32, 3, 224, 224)
    assert labels.shape == (32,)

    assert images.dtype == torch.float32
    assert labels.dtype == torch.long

    # Check image values are finite.
    assert torch.isfinite(images).all()

    # Inspect validation batch.
    val_batch = next(iter(val_loader))

    val_images = val_batch["image"]
    val_labels = val_batch["label"]

    assert val_images.shape == (32, 3, 224, 224)
    assert val_labels.shape == (32,)

    assert val_images.dtype == torch.float32
    assert val_labels.dtype == torch.long