import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def mnist_transform(normalize_to_neg_one=False):
    transform_steps = [
        transforms.ToTensor(),
    ]
    if normalize_to_neg_one:
        transform_steps.append(
            transforms.Normalize((0.5,), (0.5,))
        )
    return transforms.Compose(transform_steps)


def create_mnist_dataloaders(
    data_root,
    batch_size,
    num_workers,
    normalize_to_neg_one=False,
    persistent_workers=False,
):
    transform = mnist_transform(normalize_to_neg_one=normalize_to_neg_one)

    train_dataset = datasets.MNIST(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=data_root,
        train=False,
        download=True,
        transform=transform,
    )

    use_persistent_workers = persistent_workers and num_workers > 0
    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent_workers,
    )
    return train_loader, test_loader
