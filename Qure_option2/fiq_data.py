"""FashionIQ loaders: QuRe caption composition, positive triplets only.

Named ``fiq_data.py`` so it never shadows the ``data`` package that the
official QuRe code imports from ``third_party``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

FASHION_TYPES = ("dress", "shirt", "toptee")


def compose_caption(captions: Sequence[str]) -> str:
    """Same relative-caption composition as QuRe ``FashionIQDataset``."""
    return captions[0].strip(".?, ").capitalize() + " and " + captions[1].strip(".?, ")


def _load_image(root: Path, name: str, transform):
    return transform(Image.open(root / "images" / f"{name}.png"))


class FashionIQTrain(Dataset):
    """(reference image, target image, caption, target name); no negative image."""

    def __init__(self, root, transform, dress_types=FASHION_TYPES, limit: int | None = None):
        self.root, self.transform = Path(root), transform
        self.triplets = []
        for dress_type in dress_types:
            with (self.root / "captions" / f"cap.{dress_type}.train.json").open() as stream:
                self.triplets.extend(json.load(stream))
        if limit:
            self.triplets = self.triplets[:limit]

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, index):
        item = self.triplets[index]
        return (_load_image(self.root, item["candidate"], self.transform),
                _load_image(self.root, item["target"], self.transform),
                compose_caption(item["captions"]), item["target"])


class FashionIQGallery(Dataset):
    """Validation gallery: every image of ``image_splits/split.<type>.val.json``."""

    def __init__(self, root, dress_type, transform, names: list[str] | None = None):
        self.root, self.transform = Path(root), transform
        if names is None:
            with (self.root / "image_splits" / f"split.{dress_type}.val.json").open() as stream:
                names = json.load(stream)
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        return _load_image(self.root, name, self.transform), name


class FashionIQQueries(Dataset):
    def __init__(self, root, dress_type, transform, limit: int | None = None):
        self.root, self.transform = Path(root), transform
        with (self.root / "captions" / f"cap.{dress_type}.val.json").open() as stream:
            self.triplets = json.load(stream)
        if limit:
            self.triplets = self.triplets[:limit]

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, index):
        item = self.triplets[index]
        return (_load_image(self.root, item["candidate"], self.transform),
                compose_caption(item["captions"]), item["target"])


def collate_train(batch):
    references, targets, captions, names = zip(*batch)
    return torch.stack(references), torch.stack(targets), list(captions), list(names)


def collate_gallery(batch):
    images, names = zip(*batch)
    return torch.stack(images), list(names)


def collate_queries(batch):
    references, captions, targets = zip(*batch)
    return torch.stack(references), list(captions), list(targets)


def make_train_loader(root, transform, batch_size, num_workers, limit=None):
    return DataLoader(FashionIQTrain(root, transform, limit=limit), batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True, drop_last=True, collate_fn=collate_train)


def make_validation_loaders(root, transform, batch_size, num_workers, query_limit=None):
    loaders = {}
    for dress_type in FASHION_TYPES:
        queries = FashionIQQueries(root, dress_type, transform, limit=query_limit)
        names = None
        if query_limit:  # smoke test: small gallery that still contains every target
            with (Path(root) / "image_splits" / f"split.{dress_type}.val.json").open() as stream:
                full = json.load(stream)
            needed = {item["target"] for item in queries.triplets}
            names = sorted(needed) + [n for n in full if n not in needed][:query_limit]
        loaders[dress_type] = {
            "gallery": DataLoader(FashionIQGallery(root, dress_type, transform, names), batch_size=batch_size,
                                  shuffle=False, num_workers=num_workers, pin_memory=True, collate_fn=collate_gallery),
            "queries": DataLoader(queries, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                                  pin_memory=True, collate_fn=collate_queries),
        }
    return loaders
