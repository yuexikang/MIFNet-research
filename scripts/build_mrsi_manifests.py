#!/usr/bin/env python3
"""Build MRSI gt-pair manifests for MIFNet training and evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


DEFAULT_MRSI_ROOT = Path("/home/disk1/Data/datasets/MRSI")
DEFAULT_ARCHIVE_ROOT = Path("/home/disk1/Data/remote_archive")
DEFAULT_PROJECT_MANIFEST_DIR = Path(__file__).resolve().parents[1] / "data" / "remote_archive" / "manifests"


MODALITY_MAP = {
    "1 optical-optical": ("optical", "optical", "optical_optical"),
    "2 optical-infrared": ("optical", "infrared", "multimodal"),
    "3 optical-sar": ("optical", "sar", "multimodal"),
    "4 optical-depth": ("optical", "depth", "multimodal"),
    "5 optical-map": ("optical", "map", "multimodal"),
    "6 day-night": ("day", "night", "multimodal"),
    "scene1_SAR-LiDAR": ("sar", "lidar", "multimodal"),
    "scene2_SAR-LiDAR": ("sar", "lidar", "multimodal"),
    "scene3_Optical-LiDAR": ("optical", "lidar", "multimodal"),
    "scene3_Optical-SAR": ("optical", "sar", "multimodal"),
    "scene4_Optical-Map": ("optical", "map", "multimodal"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mrsi_root", type=Path, default=DEFAULT_MRSI_ROOT)
    parser.add_argument("--archive_root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--project_manifest_dir", type=Path, default=DEFAULT_PROJECT_MANIFEST_DIR)
    parser.add_argument("--skip_project_copy", action="store_true")
    return parser.parse_args()


def read_homography(path: Path) -> np.ndarray:
    mat = np.load(path).astype(np.float64)
    if mat.shape != (3, 3):
        mat = mat.reshape(3, 3)
    if abs(mat[2, 2]) > 1e-12:
        mat = mat / mat[2, 2]
    return mat


def write_homography_txt(path: Path, mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, mat, fmt="%.12g")


def target_image_for(seq_dir: Path, target_id: int) -> Path | None:
    for suffix in ("PNG", "png", "JPG", "jpg", "JPEG", "jpeg"):
        candidate = seq_dir / f"{target_id:02d}.{suffix}"
        if candidate.exists():
            return candidate
        candidate = seq_dir / f"{target_id}.{suffix}"
        if candidate.exists():
            return candidate
    return None


def record_group(scene_name: str) -> tuple[str, str, str]:
    return MODALITY_MAP.get(scene_name, ("unknown", "unknown", "multimodal"))


def build_records(
    dataset_root: Path,
    split: str,
    subset: str,
    gt_root: Path,
) -> list[dict]:
    records: list[dict] = []
    scene_dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()])
    for scene_dir in scene_dirs:
        modality0, modality1, pair_type = record_group(scene_dir.name)
        seq_dirs = sorted([p for p in scene_dir.iterdir() if p.is_dir()])
        for seq_dir in seq_dirs:
            image0 = seq_dir / "00.PNG"
            aux_reference = seq_dir / "00_.PNG"
            if not image0.exists():
                raise FileNotFoundError(f"Missing source image: {image0}")
            if not aux_reference.exists():
                raise FileNotFoundError(f"Missing auxiliary reference image: {aux_reference}")

            for npy_path in sorted(seq_dir.glob("*.npy")):
                try:
                    target_id = int(npy_path.stem)
                except ValueError:
                    continue
                if target_id <= 0:
                    continue
                image1 = target_image_for(seq_dir, target_id)
                if image1 is None:
                    raise FileNotFoundError(f"Missing target image for {npy_path}")

                H = read_homography(npy_path)
                gt_path = (
                    gt_root
                    / subset
                    / scene_dir.name
                    / seq_dir.name
                    / f"{target_id:02d}_H_0to1.txt"
                )
                write_homography_txt(gt_path, H)

                rec_id = f"mrsi/{subset}/{scene_dir.name}/{seq_dir.name}/{target_id:02d}"
                records.append(
                    {
                        "dataset": "MRSI",
                        "id": rec_id,
                        "split": split,
                        "mode": "gt_pairs",
                        "pair_type": pair_type,
                        "image0": str(image0),
                        "image1": str(image1),
                        "gt": str(gt_path),
                        "gt_direction": "0to1",
                        "modality0": modality0,
                        "modality1": modality1,
                        "scene": scene_dir.name,
                        "seq": seq_dir.name,
                        "target_id": target_id,
                        "subset": subset,
                        "aux_reference": str(aux_reference),
                        "notes": "MRSI source is 00.PNG; 00_.PNG is stored only as target-modality auxiliary reference.",
                    }
                )
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def validate_records(records: list[dict]) -> None:
    for rec in records:
        for key in ("image0", "image1", "gt", "aux_reference"):
            p = Path(rec[key])
            if not p.exists():
                raise FileNotFoundError(f"{key} does not exist for {rec['id']}: {p}")
        H = np.loadtxt(rec["gt"], dtype=np.float64)
        if H.shape != (3, 3):
            raise ValueError(f"GT is not 3x3 for {rec['id']}: {rec['gt']}")


def main() -> None:
    args = parse_args()
    train_root = args.mrsi_root / "expanded_MRSI_dataset"
    proposed_root = args.mrsi_root / "proposed_test_dataset"
    manifest_dir = args.archive_root / "manifests"
    gt_root = args.archive_root / "gt" / "MRSI"

    train_records = build_records(train_root, "train", "expanded_MRSI_dataset", gt_root)
    val_records = build_records(proposed_root, "val", "proposed_test_dataset", gt_root)
    test_records = [{**rec, "split": "test", "id": rec["id"].replace("/proposed_test_dataset/", "/proposed_test_dataset_test/")} for rec in val_records]

    validate_records(train_records)
    validate_records(val_records)
    validate_records(test_records)

    if len(train_records) != 600:
        raise RuntimeError(f"Expected 600 train records, found {len(train_records)}")
    if len(val_records) != 400:
        raise RuntimeError(f"Expected 400 val records, found {len(val_records)}")
    if len(test_records) != 400:
        raise RuntimeError(f"Expected 400 test records, found {len(test_records)}")

    outputs = {
        "train_MRSI_expanded_gt.jsonl": train_records,
        "val_MRSI_proposed_gt.jsonl": val_records,
        "test_MRSI_proposed_gt.jsonl": test_records,
        "MRSI_gt.jsonl": train_records + val_records + test_records,
    }
    for name, records in outputs.items():
        write_jsonl(manifest_dir / name, records)

    if not args.skip_project_copy:
        args.project_manifest_dir.mkdir(parents=True, exist_ok=True)
        for name in outputs:
            shutil.copy2(manifest_dir / name, args.project_manifest_dir / name)

    print("Wrote MRSI manifests:")
    for name, records in outputs.items():
        print(f"  {manifest_dir / name}: {len(records)}")
    if not args.skip_project_copy:
        print(f"Copied manifest files to {args.project_manifest_dir}")


if __name__ == "__main__":
    main()
