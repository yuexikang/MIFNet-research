#!/usr/bin/env python3
"""Run a trained MIFNet checkpoint on one image pair and save a match figure."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets.base_dataset import collate
from training.utils.experiments import load_experiment
from training.utils.image import ImagePreprocessor, load_image, read_image
from training.utils.tensor import batch_to_device
from training.visualization.mifnet import capture_mifnet_visuals, save_mifnet_visuals


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(name)s %(levelname)s] %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
)
logger = logging.getLogger("test_pair_mifnet")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image0", required=True)
    parser.add_argument("--image1", required=True)
    parser.add_argument("--checkpoint", required=True, help="Experiment name or checkpoint .tar path.")
    parser.add_argument("--conf", default="training/configs/xfeat_mrsi_manifest.yaml")
    parser.add_argument("--output", default="outputs/pair_test/matches.jpg")
    parser.add_argument("--resize", type=int, default=None)
    parser.add_argument("--side", default="long", choices=["long", "short", "vert", "horz"])
    parser.add_argument("--max_matches", type=int, default=300)
    parser.add_argument("--ransac_th", type=float, default=3.0)
    parser.add_argument(
        "--visualization_dir",
        default=None,
        help="Optional directory for DIFT, pre-similarity, and match panels.",
    )
    return parser.parse_args()


def resolve_path(path):
    path = Path(path)
    if path.exists():
        return path
    rooted = ROOT / path
    return rooted if rooted.exists() else path


def resolve_checkpoint(value):
    path = Path(value)
    if path.suffix == ".tar":
        return str(resolve_path(path))
    return value


def infer_resize(conf, override):
    if override is not None:
        return int(override)
    resize = conf.get("data", {}).get("preprocessing", {}).get("resize", None)
    return int(resize) if resize is not None else 768


def make_view(path, preprocessor):
    view = preprocessor(load_image(Path(path)))
    view["path"] = str(path)
    return view


def extract_matches(pred):
    keypoints0 = pred["keypoints0"][0].detach().cpu().numpy()
    keypoints1 = pred["keypoints1"][0].detach().cpu().numpy()
    if "matches0" in pred:
        matches0 = pred["matches0"][0].detach().cpu().numpy()
        scores0 = pred.get("matching_scores0", None)
        if scores0 is None:
            scores = np.ones_like(matches0, dtype=np.float32)
        else:
            scores = scores0[0].detach().cpu().numpy()
        valid = matches0 > -1
        return keypoints0[valid], keypoints1[matches0[valid]], scores[valid]
    if "matches" in pred:
        matches = pred["matches"][0].detach().cpu().numpy().astype(np.int64)
        if matches.size == 0:
            return np.empty((0, 2)), np.empty((0, 2)), np.empty((0,))
        return keypoints0[matches[:, 0]], keypoints1[matches[:, 1]], np.ones((matches.shape[0],), dtype=np.float32)
    raise KeyError(f"Cannot find matches in prediction keys: {sorted(pred.keys())}")


def ransac_inliers(pts0, pts1, threshold):
    if threshold <= 0 or pts0.shape[0] < 4:
        return None
    _, mask = cv2.findHomography(
        pts0.astype(np.float32),
        pts1.astype(np.float32),
        cv2.RANSAC,
        ransacReprojThreshold=float(threshold),
    )
    return None if mask is None else mask.ravel().astype(bool)


def draw_matches(image0_path, image1_path, pts0, pts1, scores, image_size0, image_size1, output, max_matches, inliers):
    img0 = read_image(Path(image0_path))[..., ::-1]
    img1 = read_image(Path(image1_path))[..., ::-1]
    w0, h0 = map(int, image_size0)
    w1, h1 = map(int, image_size1)
    img0 = cv2.resize(img0, (w0, h0), interpolation=cv2.INTER_LINEAR)
    img1 = cv2.resize(img1, (w1, h1), interpolation=cv2.INTER_LINEAR)

    order = np.argsort(scores)[::-1] if scores.size == pts0.shape[0] else np.arange(pts0.shape[0])
    if max_matches > 0:
        order = order[:max_matches]

    gap = 16
    canvas = np.full((max(h0, h1), w0 + gap + w1, 3), 255, dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0 + gap : w0 + gap + w1] = img1
    offset = np.array([w0 + gap, 0], dtype=np.float32)

    for idx in order:
        p0 = tuple(np.round(pts0[idx]).astype(int))
        p1 = tuple(np.round(pts1[idx] + offset).astype(int))
        color = (0, 220, 255) if inliers is None else ((40, 220, 40) if inliers[idx] else (40, 40, 230))
        cv2.line(canvas, p0, p1, color, 1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p0, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p1, 2, color, -1, lineType=cv2.LINE_AA)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    return output


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this MIFNet/DIFT inference path.")

    conf_path = resolve_path(args.conf)
    conf = OmegaConf.load(conf_path)
    preprocessor = ImagePreprocessor({"resize": infer_resize(conf, args.resize), "side": args.side})
    checkpoint = resolve_checkpoint(args.checkpoint)
    logger.info("Loading model from %s", checkpoint)
    model = load_experiment(checkpoint, conf=conf.model).cuda().eval()

    data = {
        "view0": make_view(args.image0, preprocessor),
        "view1": make_view(args.image1, preprocessor),
        "name": "pair_test",
    }
    image_size0 = data["view0"]["image_size"]
    image_size1 = data["view1"]["image_size"]
    batch = batch_to_device(collate([data]), "cuda")

    with torch.inference_mode():
        if args.visualization_dir:
            pred, captured = capture_mifnet_visuals(model, batch)
        else:
            pred = model(batch)

    pts0, pts1, scores = extract_matches(pred)
    inliers = ransac_inliers(pts0, pts1, args.ransac_th)
    output = draw_matches(
        args.image0,
        args.image1,
        pts0,
        pts1,
        scores,
        image_size0,
        image_size1,
        args.output,
        args.max_matches,
        inliers,
    )
    logger.info("Matches: %d", pts0.shape[0])
    if inliers is not None:
        logger.info("RANSAC inliers: %d / %d", int(inliers.sum()), len(inliers))
    logger.info("Saved match figure to %s", output)
    if args.visualization_dir:
        _, paths = save_mifnet_visuals(
            batch,
            pred,
            captured,
            args.visualization_dir,
            max_matches=args.max_matches,
        )
        logger.info("Saved DIFT, pre-similarity, and match panels to %s", args.visualization_dir)
        for name, path in paths.items():
            logger.info("  %s: %s", name, path)


if __name__ == "__main__":
    main()
