import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import RAW_DATA_DIR, SEED


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cifar_transform():
    return transforms.Compose([transforms.ToTensor()])


def load_cifar10(train: bool):
    return datasets.CIFAR10(
        root=str(RAW_DATA_DIR),
        train=train,
        download=True,
        transform=cifar_transform(),
    )


def make_subset(dataset, indices):
    return Subset(dataset, [int(index) for index in indices])
