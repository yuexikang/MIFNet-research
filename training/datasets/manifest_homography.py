"""Dataset for JSONL manifests with image pairs and 3x3 homographies."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from ..utils.image import ImagePreprocessor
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


def _read_homography(path: Path) -> np.ndarray:
    # manifest 中的 gt 是 image0 原图坐标到 image1 原图坐标的单应矩阵。
    # 单条样本形状为 [3, 3]，DataLoader 拼 batch 后为 [B, 3, 3]。
    if path.suffix.lower() == ".npy":
        H = np.load(str(path)).astype(np.float64)
    else:
        H = np.loadtxt(str(path), dtype=np.float64)
    if H.shape != (3, 3):
        H = H.reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H.astype(np.float32)


def _record_id(record: dict, fallback: str) -> str:
    return str(record.get("id") or record.get("name") or fallback)


class ManifestHomographyDataset(BaseDataset):
    default_conf = {
        "train_manifest": None,
        "val_manifest": None,
        "test_manifest": None,
        "manifest_path": None,
        "filter_split": True,
        "preprocessing": ImagePreprocessor.default_conf,
        "grayscale": False,
        "validate_paths": True,
        "train_size": None,
        "val_size": None,
        "test_size": None,
    }

    def _init(self, conf):
        self.preprocessor = ImagePreprocessor(conf.preprocessing)
        self.records = {
            "train": self._load_split("train"),
            "val": self._load_split("val"),
            "test": self._load_split("test"),
        }
        logger.info(
            "ManifestHomographyDataset split sizes: train=%d, val=%d, test=%d",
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
        records = [r for r in records if r.get("mode") == "gt_pairs"]
        split_size = self.conf.get(f"{split}_size", None)
        if split_size is not None:
            records = records[: int(split_size)]
        self._validate_records(records, manifest)
        return records

    def _validate_records(self, records: Iterable[dict], manifest: Path) -> None:
        if not self.conf.validate_paths:
            return
        required = ("image0", "image1", "gt")
        for i, record in enumerate(records):
            missing = [k for k in required if k not in record]
            if missing:
                raise KeyError(f"Missing {missing} in {manifest} record {i}")
            for key in required:
                path = _as_path(record[key])
                if not path.exists():
                    raise FileNotFoundError(f"{key} path does not exist in {manifest}: {path}")

    def get_dataset(self, split):
        return _ManifestHomographyTorchDataset(self.conf, self.preprocessor, self.records[split], split)


class _ManifestHomographyTorchDataset(torch.utils.data.Dataset):
    def __init__(self, conf, preprocessor: ImagePreprocessor, records: list[dict], split: str):
        self.conf = conf
        self.preprocessor = preprocessor
        self.records = records
        self.split = split

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        """读取一个图像对，并把原图 GT 换算到网络实际使用的缩放坐标系。

        单样本（尚未 collate）主要数据形式：
        - view0/view1["image"]: FloatTensor [3, H, W]，RGB，范围 [0, 1]
        - view0/view1["image_size"]: ndarray [2]，内容为 [W, H]
        - view0/view1["transform"]: ndarray [3, 3]，原图坐标 -> 缩放图坐标
        - H_0to1: ndarray [3, 3]，缩放后 image0 -> image1
        - H_0to1_orig: ndarray [3, 3]，原图 image0 -> image1
        """
        record = self.records[idx]
        image0_path = _as_path(record["image0"])
        image1_path = _as_path(record["image1"])
        gt_path = _as_path(record["gt"])

        view0 = self.preprocessor.load_image(image0_path)
        view1 = self.preprocessor.load_image(image1_path)
        H_orig = _read_homography(gt_path)
        # x1_pre = T1 @ H_orig @ inv(T0) @ x0_pre，因此训练监督必须使用 H_pre。
        H_pre = view1["transform"] @ H_orig @ np.linalg.inv(view0["transform"])
        H_pre = H_pre.astype(np.float32)
        if abs(H_pre[2, 2]) > 1e-12:
            H_pre = H_pre / H_pre[2, 2]

        view0["path"] = str(image0_path)
        view1["path"] = str(image1_path)

        return {
            # collate 后 H 均变为 FloatTensor [B, 3, 3]。
            "H_0to1": H_pre.astype(np.float32),
            "H_0to1_orig": H_orig.astype(np.float32),
            "idx": idx,
            "name": _record_id(record, f"{self.split}/{idx:06d}"),
            "scene": str(record.get("scene", "unknown")),
            "split": self.split,
            "pair_type": str(record.get("pair_type", "unknown")),
            "modality0": str(record.get("modality0", "unknown")),
            "modality1": str(record.get("modality1", "unknown")),
            "subset": str(record.get("subset", "unknown")),
            "variant": str(record.get("variant", "unknown")),
            "gt": str(gt_path),
            "target_id": int(record.get("target_id", -1)),
            "manifest_record": record,
            "view0": view0,
            "view1": view1,
        }
