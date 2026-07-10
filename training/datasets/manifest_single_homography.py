"""Single-image JSONL manifests with synthetic homography pairs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import omegaconf
import torch

from ..geometry.homography import compute_homography, sample_homography_corners, warp_points
from ..models.cache_loader import CacheLoader, pad_local_features
from ..utils.image import read_image
from ..utils.tools import fork_rng
from .augmentations import IdentityAugmentation, augmentations
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)


def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser()


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return records


def _record_id(record: dict, fallback: str) -> str:
    return str(record.get("id") or record.get("name") or fallback)


def _sample_view(img: np.ndarray, conf: dict, size: list[int]) -> dict:
    H, _, coords, _ = sample_homography_corners(img.shape[:2][::-1], **conf)
    return {
        "image": cv2.warpPerspective(img, H, tuple(size)),
        "H_": H.astype(np.float32),
        "coords": coords.astype(np.float32),
        "image_size": np.array(size, dtype=np.float32),
    }


class ManifestSingleHomographyDataset(BaseDataset):
    default_conf = {
        "train_manifest": None,
        "val_manifest": None,
        "test_manifest": None,
        "manifest_path": None,
        "filter_split": True,
        "filter_mode": "single_synth",
        "validate_paths": True,
        "train_size": None,
        "val_size": None,
        "test_size": None,
        "grayscale": False,
        "triplet": False,
        "right_only": False,
        "reseed": False,
        "homography": {
            "difficulty": 0.8,
            "translation": 1.0,
            "max_angle": 180,
            "n_angles": 10,
            "patch_shape": [768, 768],
            "min_convexity": 0.05,
        },
        "photometric": {
            "name": "bright_dark",
            "p": 0.95,
        },
        "load_features": {
            "do": False,
            **CacheLoader.default_conf,
            "collate": False,
            "thresh": 0.0,
            "max_num_keypoints": -1,
            "force_num_keypoints": False,
        },
    }

    def _init(self, conf):
        self.records = {
            "train": self._load_split("train"),
            "val": self._load_split("val"),
            "test": self._load_split("test"),
        }
        logger.info(
            "ManifestSingleHomographyDataset split sizes: train=%d, val=%d, test=%d",
            len(self.records["train"]),
            len(self.records["val"]),
            len(self.records["test"]),
        )

    def _manifest_for_split(self, split: str) -> Path | None:
        value = self.conf.get(f"{split}_manifest", None)
        if value is None:
            value = self.conf.get("manifest_path", None)
        return _as_path(value) if value is not None else None

    def _load_split(self, split: str) -> list[dict]:
        manifest = self._manifest_for_split(split)
        if manifest is None:
            return []
        if not manifest.exists():
            raise FileNotFoundError(f"Manifest not found for split {split}: {manifest}")
        records = _read_jsonl(manifest)
        if self.conf.filter_split:
            records = [r for r in records if str(r.get("split", split)) == split]
        if self.conf.filter_mode is not None:
            records = [r for r in records if r.get("mode") == self.conf.filter_mode]
        split_size = self.conf.get(f"{split}_size", None)
        if split_size is not None:
            records = records[: int(split_size)]
        self._validate_records(records, manifest)
        return records

    def _validate_records(self, records: Iterable[dict], manifest: Path) -> None:
        if not self.conf.validate_paths:
            return
        for i, record in enumerate(records):
            if "image" not in record:
                raise KeyError(f"Missing image in {manifest} record {i}")
            image = _as_path(record["image"])
            if not image.exists():
                raise FileNotFoundError(f"Image path does not exist in {manifest}: {image}")

    def get_dataset(self, split):
        return _ManifestSingleHomographyTorchDataset(self.conf, self.records[split], split)


class _ManifestSingleHomographyTorchDataset(torch.utils.data.Dataset):
    def __init__(self, conf, records: list[dict], split: str):
        self.conf = conf
        self.records = records
        self.split = split

        aug_conf = conf.photometric
        aug_name = aug_conf.name
        assert (
            aug_name in augmentations.keys()
        ), f'{aug_name} not in {" ".join(augmentations.keys())}'
        self.photo_augment = augmentations[aug_name](aug_conf)
        self.left_augment = IdentityAugmentation() if conf.right_only else self.photo_augment

        if conf.load_features.do:
            self.feature_loader = CacheLoader(conf.load_features)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        if self.conf.reseed:
            with fork_rng(self.conf.seed + idx, False):
                return self.getitem(idx)
        return self.getitem(idx)

    def _transform_keypoints(self, features, data):
        features["keypoints"] = warp_points(features["keypoints"], data["H_"], inverse=False)
        h, w = data["image"].shape[1:3]
        valid = (
            (features["keypoints"][:, 0] >= 0)
            & (features["keypoints"][:, 0] <= w - 1)
            & (features["keypoints"][:, 1] >= 0)
            & (features["keypoints"][:, 1] <= h - 1)
        )
        features["keypoints"] = features["keypoints"][valid]

        if self.conf.load_features.thresh > 0:
            valid = features["keypoint_scores"] >= self.conf.load_features.thresh
            features = {k: v[valid] for k, v in features.items()}

        n = self.conf.load_features.max_num_keypoints
        if n > -1:
            inds = np.argsort(-features["keypoint_scores"])
            features = {k: v[inds[:n]] for k, v in features.items()}
            if self.conf.load_features.force_num_keypoints:
                features = pad_local_features(features, self.conf.load_features.max_num_keypoints)
        return features

    def _read_view(self, img: np.ndarray, H_conf, patch_shape, left: bool = False) -> dict:
        data = _sample_view(img, H_conf, patch_shape)
        if left:
            data["image"] = self.left_augment(data["image"], return_tensor=True)
        else:
            data["image"] = self.photo_augment(data["image"], return_tensor=True)

        gs = data["image"].new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)
        if self.conf.grayscale:
            data["image"] = (data["image"] * gs).sum(0, keepdim=True)

        if self.conf.load_features.do:
            features = self.feature_loader({k: [v] for k, v in data.items()})
            data["cache"] = self._transform_keypoints(features, data)

        return data

    def getitem(self, idx):
        record = self.records[idx]
        image_path = _as_path(record["image"])
        img = read_image(image_path, False)
        if img is None:
            logging.warning("Image %s could not be read.", image_path)
            img = np.zeros((1024, 1024) + (() if self.conf.grayscale else (3,)))
        img = img.astype(np.float32) / 255.0
        size = img.shape[:2][::-1]
        patch_shape = list(self.conf.homography.patch_shape)

        left_conf = omegaconf.OmegaConf.to_container(self.conf.homography)
        if self.conf.right_only:
            left_conf["difficulty"] = 0.0

        view0 = self._read_view(img, left_conf, patch_shape, left=True)
        view1 = self._read_view(img, self.conf.homography, patch_shape, left=False)
        H_0to1 = compute_homography(view0["coords"], view1["coords"], [1, 1])

        view0["path"] = str(image_path)
        view1["path"] = str(image_path)

        data = {
            "name": _record_id(record, f"{self.split}/{idx:06d}"),
            "original_image_size": np.array(size),
            "H_0to1": H_0to1.astype(np.float32),
            "idx": idx,
            "split": self.split,
            "dataset": str(record.get("dataset", "unknown")),
            "mode": str(record.get("mode", "single_synth")),
            "modality": str(record.get("modality", "unknown")),
            "subset": str(record.get("subset", "unknown")),
            "source_pair_id": str(record.get("source_pair_id", "unknown")),
            "source_pair_type": str(record.get("source_pair_type", "unknown")),
            "view0": view0,
            "view1": view1,
        }

        if self.conf.triplet:
            view2 = self._read_view(img, self.conf.homography, patch_shape, left=False)
            H_0to2 = compute_homography(view0["coords"], view2["coords"], [1, 1])
            H_1to2 = compute_homography(view1["coords"], view2["coords"], [1, 1])
            data = {
                "H_0to2": H_0to2.astype(np.float32),
                "H_1to2": H_1to2.astype(np.float32),
                "view2": view2,
                **data,
            }
        return data
