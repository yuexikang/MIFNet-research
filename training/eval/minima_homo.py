"""Homography benchmark for manifest_homography-style datasets."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from ..datasets import get_dataset
from ..models.cache_loader import CacheLoader
from ..utils.export_predictions import export_predictions
from ..utils.tensor import map_tensor
from .eval_pipeline import EvalPipeline
from .io import load_model


def _as_np(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if x is None:
        return None
    return np.asarray(x)


def _normH(H):
    H = np.asarray(H, dtype=np.float64)
    d = H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0
    return H / d


def _project(H, pts):
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    ph = np.concatenate([pts.astype(np.float64), np.ones((pts.shape[0], 1))], axis=1)
    q = (_normH(H) @ ph.T).T
    return q[:, :2] / q[:, 2:3]


def _corner_error(H_est, H_gt, size_wh):
    w, h = float(size_wh[0]), float(size_wh[1])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    a = _project(H_est, corners)
    b = _project(H_gt, corners)
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def _match_acc(H_gt, pts0, pts1, thresholds):
    if pts0.shape[0] == 0:
        return {int(t): 0.0 for t in thresholds}
    errs = np.linalg.norm(_project(H_gt, pts0) - pts1.astype(np.float64), axis=1)
    return {int(t): float(np.mean(errs <= float(t))) for t in thresholds}


def _get_scalar(data, key, default="unknown"):
    value = data.get(key, default)
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[0] if len(value) else default
    return str(value)


def _error_auc(errors, thresholds):
    errors = [float(e) for e in errors if np.isfinite(e)]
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


class MinimaHomoPipeline(EvalPipeline):
    default_conf = {
        "data": {
            "batch_size": 1,
            "name": "manifest_homography",
            "num_workers": 0,
            "preprocessing": {"resize": 768, "side": "long"},
        },
        "model": {"ground_truth": {"name": None}},
        "eval": {
            "coord": "preprocessed",
            "auc_thresholds": [1, 3, 5, 7, 10, 15, 20],
            "match_acc_thresholds": [1, 3, 5],
            "ransac_th": 3.0,
            "ransac_conf": 0.999,
            "max_iters": 10000,
            "min_matches": 4,
            "pred_file": None,
            "val_test_same_set": False,
        },
    }

    export_keys = [
        "keypoints0",
        "keypoints1",
        "matches0",
        "matches1",
        "matching_scores0",
        "matching_scores1",
    ]

    def _init(self, conf):
        pass

    @classmethod
    def get_dataloader(cls, data_conf=None):
        data_conf = data_conf if data_conf is not None else cls.default_conf["data"]
        if isinstance(data_conf, dict):
            data_conf = OmegaConf.create(data_conf)
        dataset = get_dataset(str(data_conf.name))(data_conf)
        return dataset.get_data_loader("test")

    def get_predictions(self, experiment_dir, model=None, overwrite=False):
        pred_override = self.conf.eval.get("pred_file", None)
        if pred_override:
            pred_file = Path(pred_override)
            assert pred_file.exists(), f"pred_file not found: {pred_file}"
            return pred_file

        pred_file = experiment_dir / "predictions.h5"
        if not pred_file.exists() or overwrite:
            if model is None:
                model = load_model(self.conf.model, self.conf.checkpoint)
            export_predictions(
                self.get_dataloader(self.conf.data),
                model,
                pred_file,
                keys=self.export_keys,
                optional_keys=[],
            )
        return pred_file

    def _estimate_h(self, pts0, pts1):
        conf = self.conf.eval
        if pts0.shape[0] < int(conf.min_matches):
            return None, None
        H, inliers = cv2.findHomography(
            pts0.astype(np.float32),
            pts1.astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=float(conf.ransac_th),
            maxIters=int(conf.max_iters),
            confidence=float(conf.ransac_conf),
        )
        return H, inliers

    def run_eval(self, loader, pred_file):
        conf = self.conf.eval
        auc_thresholds = list(conf.auc_thresholds)
        acc_thresholds = [int(t) for t in conf.match_acc_thresholds]
        cache_loader = CacheLoader(
            {"path": str(pred_file), "collate": False, "add_data_path": False}
        ).eval()

        overall = defaultdict(list)
        per_scene = defaultdict(lambda: defaultdict(list))
        per_group = {
            "scene": defaultdict(lambda: defaultdict(list)),
            "pair_type": defaultdict(lambda: defaultdict(list)),
            "modality_pair": defaultdict(lambda: defaultdict(list)),
            "subset": defaultdict(lambda: defaultdict(list)),
            "variant": defaultdict(lambda: defaultdict(list)),
        }

        for data in tqdm(loader, desc="minima_homo"):
            pred = cache_loader(data)
            data = map_tensor(data, lambda x: x[0])

            scene = _get_scalar(data, "scene", "all")
            modality0 = _get_scalar(data, "modality0", "unknown")
            modality1 = _get_scalar(data, "modality1", "unknown")
            groups = {
                "scene": scene,
                "pair_type": _get_scalar(data, "pair_type", "unknown"),
                "modality_pair": f"{modality0}-{modality1}",
                "subset": _get_scalar(data, "subset", "unknown"),
                "variant": _get_scalar(data, "variant", "unknown"),
            }

            k0 = _as_np(pred["keypoints0"]).astype(np.float64)
            k1 = _as_np(pred["keypoints1"]).astype(np.float64)
            matches0 = _as_np(pred["matches0"]).astype(np.int64)
            valid = np.where(matches0 >= 0)[0]
            pts0 = k0[valid]
            pts1 = k1[matches0[valid]]

            if str(conf.coord) == "original":
                T0 = _as_np(data["view0"]["transform"]).astype(np.float64)
                T1 = _as_np(data["view1"]["transform"]).astype(np.float64)
                pts0 = _project(np.linalg.inv(T0), pts0)
                pts1 = _project(np.linalg.inv(T1), pts1)
                H_gt = _as_np(data.get("H_0to1_orig", None))
                if H_gt is None or np.size(H_gt) == 0:
                    H_gt = np.linalg.inv(T1) @ _as_np(data["H_0to1"]) @ T0
                size0 = _as_np(data["view0"]["original_image_size"])
            else:
                H_gt = _as_np(data["H_0to1"])
                size0 = _as_np(data["view0"]["image_size"])

            H_est, inliers = self._estimate_h(pts0, pts1)
            n_inliers = int(np.sum(inliers > 0)) if inliers is not None else 0
            if H_est is None:
                corner_err = float("inf")
                herr = float("inf")
                acc = {t: 0.0 for t in acc_thresholds}
            else:
                corner_err = _corner_error(H_est, H_gt, size0)
                herr = float(np.linalg.norm((_normH(H_est) - _normH(H_gt)).reshape(-1), ord=2))
                acc = _match_acc(H_gt, pts0, pts1, acc_thresholds)

            overall["CornerErr(px)"].append(corner_err)
            overall["Herr"].append(herr)
            overall["#Matches"].append(int(pts0.shape[0]))
            overall["#Inliers"].append(n_inliers)
            overall["RANSACSuccess"].append(float(np.isfinite(corner_err)))
            per_scene[scene]["CornerErr(px)"].append(corner_err)
            per_scene[scene]["Herr"].append(herr)
            per_scene[scene]["#Matches"].append(int(pts0.shape[0]))
            per_scene[scene]["#Inliers"].append(n_inliers)
            per_scene[scene]["RANSACSuccess"].append(float(np.isfinite(corner_err)))
            for group_name, group_value in groups.items():
                per_group[group_name][group_value]["CornerErr(px)"].append(corner_err)
                per_group[group_name][group_value]["Herr"].append(herr)
                per_group[group_name][group_value]["#Matches"].append(int(pts0.shape[0]))
                per_group[group_name][group_value]["#Inliers"].append(n_inliers)
                per_group[group_name][group_value]["RANSACSuccess"].append(float(np.isfinite(corner_err)))
            for t in acc_thresholds:
                overall[f"MatchAcc@{t}px"].append(acc[t])
                per_scene[scene][f"MatchAcc@{t}px"].append(acc[t])
                for group_name, group_value in groups.items():
                    per_group[group_name][group_value][f"MatchAcc@{t}px"].append(acc[t])

        def mean_finite(values):
            values = [v for v in values if np.isfinite(v)]
            return float(np.mean(values)) if values else float("nan")

        def add_metric_summary(prefix, metrics):
            out = {
                f"{prefix}num_pairs": float(len(metrics["CornerErr(px)"])),
                f"{prefix}CornerErr_mean(px)": mean_finite(metrics["CornerErr(px)"]),
                f"{prefix}Herr_mean": mean_finite(metrics["Herr"]),
                f"{prefix}Matches_mean": float(np.mean(metrics["#Matches"])) if metrics["#Matches"] else float("nan"),
                f"{prefix}Inliers_mean": float(np.mean(metrics["#Inliers"])) if metrics["#Inliers"] else float("nan"),
                f"{prefix}RANSACSuccess_mean": float(np.mean(metrics["RANSACSuccess"])) if metrics["RANSACSuccess"] else float("nan"),
            }
            out.update(
                {
                    f"{prefix}AUC_{k}": v
                    for k, v in _error_auc(metrics["CornerErr(px)"], auc_thresholds).items()
                }
            )
            for th in acc_thresholds:
                out[f"{prefix}MatchAcc@{th}px_mean"] = (
                    float(np.mean(metrics[f"MatchAcc@{th}px"]))
                    if metrics[f"MatchAcc@{th}px"]
                    else float("nan")
                )
            return out

        summaries = {
            "CornerErr_mean(px)": mean_finite(overall["CornerErr(px)"]),
            "Herr_mean": mean_finite(overall["Herr"]),
            "Matches_mean": float(np.mean(overall["#Matches"])) if overall["#Matches"] else float("nan"),
            "Inliers_mean": float(np.mean(overall["#Inliers"])) if overall["#Inliers"] else float("nan"),
            "RANSACSuccess_mean": float(np.mean(overall["RANSACSuccess"])) if overall["RANSACSuccess"] else float("nan"),
            "ValTestSameSet": float(bool(conf.get("val_test_same_set", False))),
            "num_pairs": float(len(overall["CornerErr(px)"])),
        }
        summaries.update({f"AUC_{k}": v for k, v in _error_auc(overall["CornerErr(px)"], auc_thresholds).items()})
        for t in acc_thresholds:
            summaries[f"MatchAcc@{t}px_mean"] = float(np.mean(overall[f"MatchAcc@{t}px"]))
        for scene, metrics in per_scene.items():
            summaries.update(add_metric_summary(f"scene/{scene}/", metrics))
        for group_name, group_values in per_group.items():
            for group_value, metrics in group_values.items():
                summaries.update(add_metric_summary(f"{group_name}/{group_value}/", metrics))

        return summaries, {}, dict(overall)
