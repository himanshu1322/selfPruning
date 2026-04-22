"""
utils/data_loader.py
---------------------
CIFAR-10 DataLoader factory with standard augmentation.
"""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(batch_size: int = 128,
                    data_dir:   str = "./data",
                    num_workers: int = 2):
    """
    Download (if needed) and return train / test DataLoaders for CIFAR-10.

    Train transforms : RandomCrop + HorizontalFlip + Normalize
    Test  transforms : Normalize only
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10(data_dir, train=True,
                                download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(data_dir, train=False,
                                download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=256,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, test_loader
