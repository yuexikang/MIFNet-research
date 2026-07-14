#!/usr/bin/env python3
"""Evaluate MIFNet on manifest_homography GT-pair datasets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from pprint import pprint

import h5py
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets import get_dataset
from training.eval import get_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conf",
        default="training/configs/xfeat_swinmatcherbit_all_manifest.yaml",
        help="YAML config with model and benchmarks.minima_homo sections.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint .tar path or experiment name.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Directory where predictions.h5, results.h5, summaries.json are written.",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--test_size", type=int, default=None)
    parser.add_argument(
        "--test_manifest",
        default=None,
        help="Override the benchmark test manifest, e.g. *_multimodal.jsonl.",
    )
    parser.add_argument("--ensemble_size", type=int, default=None)
    parser.add_argument("--ransac_th", type=float, default=None)
    parser.add_argument("--coord", choices=["original", "preprocessed"], default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "dotlist",
        nargs="*",
        help="Extra OmegaConf overrides, e.g. benchmarks.minima_homo.data.test_manifest=...",
    )
    return parser.parse_args()


def _finite_mean(values):
    values = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def _auc(errors, thresholds):
    errors = [float(e) for e in errors if np.isfinite(float(e))]
    if not errors:
        return {f"auc@{int(t)}": 0.0 for t in thresholds}
    errors = [0.0] + sorted(errors)
    recall = list(np.linspace(0, 1, len(errors)))
    out = {}
    for threshold in thresholds:
        threshold = float(threshold)
        last_index = int(np.searchsorted(errors, threshold))
        last_index = max(last_index, 1)
        y = recall[:last_index] + [recall[last_index - 1]]
        x = errors[:last_index] + [threshold]
        out[f"auc@{int(threshold)}"] = float(np.trapz(y, x) / threshold)
    return out


def _summarize_rows(rows, auc_thresholds=(1, 3, 5, 7, 10, 15, 20)):
    if not rows:
        return {}
    corner = [r["CornerErr(px)"] for r in rows]
    out = {
        "num_pairs": len(rows),
        "CornerErr_mean(px)": _finite_mean(corner),
        "Herr_mean": _finite_mean([r["Herr"] for r in rows]),
        "Matches_mean": float(np.mean([r["matches"] for r in rows])),
        "Inliers_mean": float(np.mean([r["inliers"] for r in rows])),
        "RANSACSuccess_mean": float(np.mean([r["RANSACSuccess"] for r in rows])),
    }
    out.update({f"AUC_{k}": v for k, v in _auc(corner, auc_thresholds).items()})
    for th in [1, 3, 5]:
        out[f"MatchAcc@{th}px_mean"] = float(np.mean([r[f"MatchAcc@{th}px"] for r in rows]))
    return out


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _write_group_csv(path, group_name, grouped):
    fieldnames = [
        group_name,
        "num_pairs",
        "CornerErr_mean(px)",
        "Herr_mean",
        "Matches_mean",
        "Inliers_mean",
        "RANSACSuccess_mean",
        "AUC_auc@1",
        "AUC_auc@3",
        "AUC_auc@5",
        "AUC_auc@7",
        "AUC_auc@10",
        "AUC_auc@15",
        "AUC_auc@20",
        "MatchAcc@1px_mean",
        "MatchAcc@3px_mean",
        "MatchAcc@5px_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key, summary in sorted(grouped.items()):
            row = {group_name: key, **summary}
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def export_grouped_reports(output, eval_conf):
    results_path = output / "results.h5"
    if not results_path.exists():
        return

    data_conf = OmegaConf.create(OmegaConf.to_container(eval_conf.data, resolve=True))
    data_conf.batch_size = 1
    data_conf.num_workers = 0
    dataset = get_dataset(data_conf.name)(data_conf)
    records = dataset.records["test"]

    with h5py.File(str(results_path), "r") as hfile:
        arrays = {k: np.array(v) for k, v in hfile.items()}

    n = min(len(records), len(arrays["CornerErr(px)"]))
    rows = []
    for i in range(n):
        record = records[i]
        modality_pair = f"{record.get('modality0', 'unknown')}-{record.get('modality1', 'unknown')}"
        row = {
            "scene": record.get("scene", "unknown"),
            "subset": record.get("subset", "unknown"),
            "modality_pair": modality_pair,
            "pair_type": record.get("pair_type", "unknown"),
            "variant": record.get("variant", "unknown"),
            "id": record.get("id", str(i)),
            "image0": Path(record.get("image0", "")).name,
            "image1": Path(record.get("image1", "")).name,
            "matrix": Path(record.get("gt", "")).name,
            "matches": int(arrays["#Matches"][i]),
            "inliers": int(arrays["#Inliers"][i]),
            "CornerErr(px)": float(arrays["CornerErr(px)"][i]),
            "Herr": float(arrays["Herr"][i]),
            "RANSACSuccess": float(np.isfinite(arrays["CornerErr(px)"][i])),
        }
        for th in [1, 3, 5]:
            key = f"MatchAcc@{th}px"
            row[key] = float(arrays[key][i]) if key in arrays else float("nan")
        rows.append(row)

    pair_fields = [
        "scene",
        "subset",
        "modality_pair",
        "pair_type",
        "variant",
        "id",
        "image0",
        "image1",
        "matrix",
        "matches",
        "inliers",
        "CornerErr(px)",
        "Herr",
        "RANSACSuccess",
        "MatchAcc@1px",
        "MatchAcc@3px",
        "MatchAcc@5px",
    ]
    with (output / "pair_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pair_fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped_summary = {"overall": _summarize_rows(rows)}
    for group_name in ["modality_pair", "pair_type", "subset", "variant", "scene"]:
        grouped_rows = defaultdict(list)
        for row in rows:
            grouped_rows[row[group_name]].append(row)
        grouped_summary[f"by_{group_name}"] = {
            key: _summarize_rows(value) for key, value in sorted(grouped_rows.items())
        }

    _write_json(output / "grouped_summary.json", grouped_summary)
    _write_group_csv(output / "modality_metrics.csv", "modality_pair", grouped_summary["by_modality_pair"])
    _write_group_csv(output / "pair_type_metrics.csv", "pair_type", grouped_summary["by_pair_type"])
    _write_group_csv(output / "subset_metrics.csv", "subset", grouped_summary["by_subset"])

    for modality_pair, summary in grouped_summary["by_modality_pair"].items():
        safe_name = modality_pair.replace("/", "_")
        group_dir = output / "by_modality_pair" / safe_name
        _write_json(group_dir / "summary.json", summary)
        with (group_dir / "pair_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=pair_fields)
            writer.writeheader()
            writer.writerows([r for r in rows if r["modality_pair"] == modality_pair])


def main() -> None:
    args = parse_args()
    base = OmegaConf.load(args.conf)
    base = OmegaConf.merge(base, OmegaConf.from_cli(args.dotlist))

    eval_conf = OmegaConf.create(
        OmegaConf.to_container(base.benchmarks.minima_homo, resolve=True)
    )
    OmegaConf.set_struct(eval_conf, False)
    eval_conf.checkpoint = args.checkpoint
    eval_conf.model = OmegaConf.create(OmegaConf.to_container(base.model, resolve=True))

    OmegaConf.set_struct(eval_conf.data, False)
    eval_conf.data.batch_size = int(args.batch_size)
    eval_conf.data.num_workers = int(args.num_workers)
    if args.test_manifest is not None:
        eval_conf.data.test_manifest = args.test_manifest
    if args.test_size is not None:
        eval_conf.data.test_size = int(args.test_size)

    OmegaConf.set_struct(eval_conf.model, False)
    if args.ensemble_size is not None:
        eval_conf.model.sd_feature.ensemble_size = int(args.ensemble_size)
    if args.ransac_th is not None:
        eval_conf.eval.ransac_th = float(args.ransac_th)
    if args.coord is not None:
        eval_conf.eval.coord = args.coord

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pipeline = get_benchmark("minima_homo")(eval_conf)
    summary, _, _ = pipeline.run(
        output,
        overwrite=args.overwrite,
        overwrite_eval=args.overwrite,
    )
    export_grouped_reports(output, eval_conf)
    pprint(summary)
    print(f"saved_to: {output}")
    print(f"summary_json: {output / 'summaries.json'}")

    with (output / "summary_flat.txt").open("w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")
    with (output / "command_conf.json").open("w", encoding="utf-8") as f:
        json.dump(OmegaConf.to_container(eval_conf, resolve=True), f, indent=2)


if __name__ == "__main__":
    main()
