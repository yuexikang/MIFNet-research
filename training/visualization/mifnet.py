"""Validation visualizations for MIFNet's DIFT and matching features."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def _as_bgr(image: torch.Tensor) -> np.ndarray:
    image = image.detach().float().cpu()
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = image.permute(1, 2, 0)
    image = image.numpy()
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    if image.ndim == 2 or image.shape[-1] == 1:
        image = image[..., 0] if image.ndim == 3 else image
        image = np.repeat(image[..., None], 3, axis=-1)
    image = image[..., :3]
    image -= image.min()
    image /= max(float(image.max()), 1e-6)
    return cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _put_label(image: np.ndarray, text: str | list[str]) -> np.ndarray:
    out = image.copy()
    lines = text if isinstance(text, list) else [text]
    height = 8 + 22 * len(lines)
    cv2.rectangle(out, (0, 0), (out.shape[1], height), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(
            out,
            str(line),
            (8, 21 + 22 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def _short_path(value, max_chars: int = 72) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    value = str(value)
    if len(value) <= max_chars:
        return value
    parts = Path(value).parts
    tail = str(Path(*parts[-4:])) if len(parts) >= 4 else value[-max_chars:]
    return f".../{tail}"[-max_chars:]


def _feature_heatmap(feature: torch.Tensor, out_hw: tuple[int, int]) -> np.ndarray:
    feature = feature.detach().float().cpu()
    feature = torch.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0)
    activation = torch.linalg.vector_norm(feature, ord=2, dim=0).numpy()
    activation -= activation.min()
    activation /= max(float(activation.max()), 1e-6)
    activation = cv2.resize(
        (activation * 255).astype(np.uint8),
        (out_hw[1], out_hw[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    return cv2.applyColorMap(activation, cv2.COLORMAP_TURBO)


def _pca_colors(features: torch.Tensor) -> np.ndarray:
    x = features.detach().float().cpu().numpy()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - x.mean(axis=0, keepdims=True)
    if x.shape[0] < 2 or np.max(np.abs(x)) < 1e-8:
        return np.full((x.shape[0], 3), 127, dtype=np.uint8)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    rgb = x @ vt[:3].T
    if rgb.shape[1] < 3:
        rgb = np.pad(rgb, ((0, 0), (0, 3 - rgb.shape[1])))
    lo = np.percentile(rgb, 2, axis=0, keepdims=True)
    hi = np.percentile(rgb, 98, axis=0, keepdims=True)
    rgb = (rgb - lo) / np.maximum(hi - lo, 1e-6)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _sparse_descriptor_panel(
    image: np.ndarray, keypoints: torch.Tensor, descriptors: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    points = keypoints.detach().float().cpu().numpy()
    colors = _pca_colors(descriptors)
    norms = torch.linalg.vector_norm(descriptors.detach().float(), ord=2, dim=-1)
    norms = norms.cpu().numpy()
    norms = (norms - norms.min()) / max(float(norms.max() - norms.min()), 1e-6)
    pca_panel = cv2.addWeighted(image, 0.42, np.zeros_like(image), 0.58, 0)
    norm_panel = cv2.addWeighted(image, 0.42, np.zeros_like(image), 0.58, 0)
    for point, color, value in zip(points, colors, norms):
        xy = tuple(np.round(point).astype(int))
        bgr = tuple(int(channel) for channel in color[::-1])
        heat = tuple(int(channel) for channel in cv2.applyColorMap(
            np.array([[int(value * 255)]], dtype=np.uint8), cv2.COLORMAP_TURBO
        )[0, 0])
        cv2.circle(pca_panel, xy, 3, bgr, -1, lineType=cv2.LINE_AA)
        cv2.circle(norm_panel, xy, 3, heat, -1, lineType=cv2.LINE_AA)
    return pca_panel, norm_panel


def _hconcat(images: list[np.ndarray]) -> np.ndarray:
    height = max(image.shape[0] for image in images)
    padded = [
        cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        for image in images
    ]
    return cv2.hconcat(padded)


def _vconcat(images: list[np.ndarray]) -> np.ndarray:
    width = max(image.shape[1] for image in images)
    padded = [
        cv2.copyMakeBorder(image, 0, 0, 0, width - image.shape[1], cv2.BORDER_CONSTANT)
        for image in images
    ]
    return cv2.vconcat(padded)


def _project_homography(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points.astype(np.float64), np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    projected = (H @ homogeneous.T).T
    denominator = projected[:, 2:3]
    denominator[np.abs(denominator) < 1e-8] = 1e-8
    return projected[:, :2] / denominator


def _matches_panel(data: dict, pred: dict, max_matches: int) -> np.ndarray:
    image0 = _as_bgr(data["view0"]["image"][0])
    image1 = _as_bgr(data["view1"]["image"][0])
    image0 = _put_label(image0, ["image0", _short_path(data["view0"].get("path", ""))])
    image1 = _put_label(image1, ["image1", _short_path(data["view1"].get("path", ""))])
    canvas = _hconcat([image0, image1])
    offset = image0.shape[1]

    keypoints0 = pred["keypoints0"][0].detach().float().cpu().numpy()
    keypoints1 = pred["keypoints1"][0].detach().float().cpu().numpy()
    matches0 = pred["matches0"][0].detach().cpu().numpy()
    scores0 = pred["matching_scores0"][0].detach().float().cpu().numpy()
    valid = np.where(matches0 >= 0)[0]
    valid = valid[np.argsort(scores0[valid])[::-1]]
    if max_matches > 0:
        valid = valid[:max_matches]

    has_ground_truth = "H_0to1" in data
    correct = np.zeros(len(valid), dtype=bool)
    if has_ground_truth and len(valid):
        H = data["H_0to1"][0].detach().float().cpu().numpy()
        errors = np.linalg.norm(
            _project_homography(H, keypoints0[valid]) - keypoints1[matches0[valid]], axis=1
        )
        correct = errors <= 3.0

    for index, is_correct in zip(valid, correct):
        p0 = tuple(np.round(keypoints0[index]).astype(int))
        p1 = tuple(np.round(keypoints1[matches0[index]] + [offset, 0]).astype(int))
        color = (0, 220, 255) if not has_ground_truth else ((0, 220, 0) if is_correct else (0, 0, 235))
        cv2.circle(canvas, p0, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, p0, p1, color, 1, lineType=cv2.LINE_AA)
    return _put_label(
        canvas,
        [
            f"final matches: {len(valid)} shown",
            (
                f"GT correct: {int(correct.sum())}/{len(valid)} at 3px"
                if has_ground_truth
                else "GT correctness unavailable"
            ),
        ],
    )


@torch.no_grad()
def capture_mifnet_visuals(model, data: dict) -> tuple[dict, dict]:
    """Run one inference with temporary capture of non-persistent features."""
    model_core = model.module if hasattr(model, "module") else model
    matcher = model_core.matcher
    sd_feature = model_core.sd_feature
    was_training = model.training
    matcher.capture_visuals = True
    matcher.last_visual_features = {}
    sd_feature.capture_visuals = True
    sd_feature.last_feature_maps = None
    model.eval()
    try:
        pred = model(data)
        captured = {
            "dift0": pred["dift_feature_map0"].detach(),
            "dift1": pred["dift_feature_map1"].detach(),
            **{key: value.detach() for key, value in matcher.last_visual_features.items()},
        }
    finally:
        matcher.capture_visuals = False
        matcher.last_visual_features = {}
        sd_feature.capture_visuals = False
        sd_feature.last_feature_maps = None
        model.train(was_training)
    return pred, captured


def save_mifnet_visuals(
    data: dict, pred: dict, captured: dict, output_dir: str | Path, max_matches: int = 200
) -> tuple[dict[str, np.ndarray], dict[str, Path]]:
    """Render SwinMatcher-style panels and save both step and latest copies."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image0 = _as_bgr(data["view0"]["image"][0])
    image1 = _as_bgr(data["view1"]["image"][0])
    h0, w0 = image0.shape[:2]
    h1, w1 = image1.shape[:2]

    dift_panel = _vconcat(
        [
            _hconcat(
                [
                    _put_label(image0, ["image0", _short_path(data["view0"].get("path", ""))]),
                    _put_label(_feature_heatmap(captured["dift0"][0], (h0, w0)), "image0 DIFT feature norm"),
                ]
            ),
            _hconcat(
                [
                    _put_label(image1, ["image1", _short_path(data["view1"].get("path", ""))]),
                    _put_label(_feature_heatmap(captured["dift1"][0], (h1, w1)), "image1 DIFT feature norm"),
                ]
            ),
        ]
    )

    pre0_pca, pre0_norm = _sparse_descriptor_panel(
        image0, pred["keypoints0"][0], captured["pre_similarity0"][0]
    )
    pre1_pca, pre1_norm = _sparse_descriptor_panel(
        image1, pred["keypoints1"][0], captured["pre_similarity1"][0]
    )
    pre_similarity_panel = _vconcat(
        [
            _hconcat(
                [
                    _put_label(image0, "image0"),
                    _put_label(pre0_pca, "image0 pre-similarity PCA-RGB"),
                    _put_label(pre0_norm, "image0 pre-similarity descriptor norm"),
                ]
            ),
            _hconcat(
                [
                    _put_label(image1, "image1"),
                    _put_label(pre1_pca, "image1 pre-similarity PCA-RGB"),
                    _put_label(pre1_norm, "image1 pre-similarity descriptor norm"),
                ]
            ),
        ]
    )

    panels = {
        "dift_features": dift_panel,
        "pre_similarity_features": pre_similarity_panel,
        "matches": _matches_panel(data, pred, max_matches),
    }
    paths = {}
    for name, panel in panels.items():
        path = output_dir / f"{name}.jpg"
        if not cv2.imwrite(str(path), panel):
            raise IOError(f"Failed to save visualization: {path}")
        paths[name] = path
        cv2.imwrite(str(output_dir.parent / f"latest_{name}.jpg"), panel)
    return panels, paths
