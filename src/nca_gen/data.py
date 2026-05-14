from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import FakeData
from torchvision.transforms import InterpolationMode


@dataclass
class DataSpec:
    dataset: str = "nkirschi/oxford-flowers"
    split: str = "train"
    image_size: int = 64
    batch_size: int = 16
    num_workers: int = 4
    cache_dir: str | None = None
    limit: int | None = None
    augment: bool = True
    shuffle: bool = True
    drop_last: bool = True


def image_transform(image_size: int, augment: bool) -> transforms.Compose:
    ops: list[Any] = [
        transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(image_size),
    ]
    if augment:
        ops.append(transforms.RandomHorizontalFlip())
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


class HuggingFaceImageDataset(Dataset[torch.Tensor]):
    def __init__(
        self,
        name: str,
        split: str,
        image_size: int,
        cache_dir: str | None,
        limit: int | None,
        augment: bool,
    ):
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "The Hugging Face `datasets` package is required for real datasets. "
                "Install with `python -m pip install -e .` or use `--dataset fake`."
            ) from exc

        ds = load_dataset(name, split=split, cache_dir=cache_dir)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))
        self.ds = ds
        self.transform = image_transform(image_size, augment=augment)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> torch.Tensor:
        item = self.ds[index]
        image = item["image"]
        return self.transform(image.convert("RGB"))


class ImageOnlyDataset(Dataset[torch.Tensor]):
    def __init__(self, dataset: Dataset[Any]):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> torch.Tensor:
        item = self.dataset[index]
        if isinstance(item, tuple):
            return item[0]
        return item


def make_dataloader(spec: DataSpec) -> DataLoader[torch.Tensor]:
    if spec.dataset == "fake":
        transform = image_transform(spec.image_size, augment=spec.augment)
        dataset: Dataset[torch.Tensor] = ImageOnlyDataset(
            FakeData(
                size=spec.limit or 512,
                image_size=(3, spec.image_size, spec.image_size),
                num_classes=102,
                transform=transform,
            )
        )
    else:
        dataset = HuggingFaceImageDataset(
            spec.dataset,
            spec.split,
            spec.image_size,
            spec.cache_dir,
            spec.limit,
            spec.augment,
        )

    return DataLoader(
        dataset,
        batch_size=spec.batch_size,
        shuffle=spec.shuffle,
        drop_last=spec.drop_last,
        num_workers=spec.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )


def infinite_batches(loader: DataLoader[torch.Tensor]):
    while True:
        for batch in loader:
            yield batch
