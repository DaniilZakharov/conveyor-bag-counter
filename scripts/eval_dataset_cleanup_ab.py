"""A/B experiment comparing detector quality trained on raw pseudo-labels vs manually cleaned labels.

Trains identical Faster R-CNN MobileNetV3-Large FPN models (same seed, schedule, augmentations)
on:
  - Run A: data/dataset/annotations/raw_pseudo_train.json (pre-cleanup)
  - Run B: data/dataset/annotations/train_clean.json      (post-cleanup)
and evaluates both (plus Baseline 0 heuristic) on the frozen human-verified val_clean.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as tvf


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Detection quality metrics evaluated on frozen human-verified val_clean.json."""

    name: str
    ap_50: float
    ap_75: float
    map_50_95: float
    precision_50: float
    recall_50: float
    f1_50: float
    tp_50: int
    fp_50: int
    fn_50: int
    empty_frame_fp: int
    mean_iou_50: float
    train_seconds: float


class CocoBagDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    """Minimal single-class COCO dataset loader for torchvision detection models."""

    def __init__(
        self,
        images_dir: Path,
        ann_path: Path,
        augment: bool = False,
    ) -> None:
        self.images_dir = images_dir
        self.augment = augment
        payload = json.loads(ann_path.read_text(encoding="utf-8"))

        self.images: list[dict[str, Any]] = sorted(payload["images"], key=lambda im: int(im["id"]))
        anns_by_img: dict[int, list[list[float]]] = defaultdict(list)
        for ann in payload["annotations"]:
            x, y, w, h = (float(v) for v in ann["bbox"])
            if w > 0.5 and h > 0.5:
                anns_by_img[int(ann["image_id"])].append([x, y, x + w, y + h])

        self.boxes_by_idx: list[list[list[float]]] = [
            anns_by_img[int(im["id"])] for im in self.images
        ]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        im_meta = self.images[idx]
        img_path = self.images_dir / str(im_meta["file_name"])
        with Image.open(img_path) as im:
            img_rgb = im.convert("RGB")

        tensor = tvf.pil_to_tensor(img_rgb).float() / 255.0

        if self.augment:
            # Mild illumination jitter matching conveyor lighting shifts (no geometry distortion).
            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            tensor = tvf.adjust_brightness(tensor, brightness)
            tensor = tvf.adjust_contrast(tensor, contrast)

        raw_boxes = self.boxes_by_idx[idx]
        if raw_boxes:
            boxes = torch.tensor(raw_boxes, dtype=torch.float32)
            labels = torch.ones((len(raw_boxes),), dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(im_meta["id"])], dtype=torch.int64),
        }
        return tensor, target


def _collate_fn(
    batch: Sequence[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def set_seed(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducible A/B runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_detector() -> torch.nn.Module:
    """Create Faster R-CNN MobileNetV3-Large FPN configured for 640x360 single-class bags."""
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
        min_size=360,
        max_size=640,
    )
    in_features = int(model.roi_heads.box_predictor.cls_score.in_features)  # type: ignore[union-attr]
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    return model


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between [N, 4] and [M, 4] xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.clip(rb - lt, a_min=0.0, a_max=None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0.0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0.0, None
    )
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0.0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0.0, None
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.asarray(inter / np.maximum(union, 1e-6), dtype=np.float32)


def compute_coco_ap(
    preds_by_file: dict[str, list[tuple[float, float, float, float, float]]],
    gts_by_file: dict[str, list[tuple[float, float, float, float]]],
    iou_threshold: float,
) -> float:
    """Compute COCO 101-point interpolated AP at a single IoU threshold."""
    total_gt = sum(len(v) for v in gts_by_file.values())
    if total_gt == 0:
        return 0.0

    all_preds: list[tuple[str, float, tuple[float, float, float, float]]] = []
    for fname, dets in preds_by_file.items():
        for x1, y1, x2, y2, score in dets:
            all_preds.append((fname, score, (x1, y1, x2, y2)))

    if not all_preds:
        return 0.0

    all_preds.sort(key=lambda item: item[1], reverse=True)
    matched: dict[str, set[int]] = {fname: set() for fname in gts_by_file}

    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)

    for idx, (fname, _score, box) in enumerate(all_preds):
        gt_boxes = gts_by_file.get(fname, [])
        if not gt_boxes:
            fp[idx] = 1.0
            continue

        ious = _box_iou_matrix(
            np.asarray([box], dtype=np.float32),
            np.asarray(gt_boxes, dtype=np.float32),
        )[0]
        best_iou = -1.0
        best_gt = -1
        used = matched[fname]
        for gt_idx, val in enumerate(ious):
            if gt_idx in used:
                continue
            if float(val) > best_iou:
                best_iou = float(val)
                best_gt = gt_idx

        if best_gt >= 0 and best_iou >= iou_threshold:
            tp[idx] = 1.0
            used.add(best_gt)
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # COCO 101-point precision envelope
    recall_points = np.linspace(0.0, 1.0, 101)
    ap_vals = [
        float(np.max(precisions[recalls >= r])) if np.any(recalls >= r) else 0.0
        for r in recall_points
    ]
    return float(np.mean(ap_vals))


def evaluate_predictions(
    name: str,
    preds_by_file: dict[str, list[tuple[float, float, float, float, float]]],
    gts_by_file: dict[str, list[tuple[float, float, float, float]]],
    score_threshold: float,
    train_seconds: float,
) -> EvalMetrics:
    """Compute COCO mAP and fixed-threshold operating metrics on val_clean.json."""
    iou_thresholds = [0.50 + 0.05 * i for i in range(10)]
    aps = [compute_coco_ap(preds_by_file, gts_by_file, thr) for thr in iou_thresholds]
    ap_50 = aps[0]
    ap_75 = aps[5]
    map_50_95 = float(np.mean(aps))

    tp = 0
    fp = 0
    fn = 0
    empty_frame_fp = 0
    matched_ious: list[float] = []

    for fname, gt_boxes in gts_by_file.items():
        filtered = [det for det in preds_by_file.get(fname, []) if det[4] >= score_threshold]
        filtered.sort(key=lambda d: d[4], reverse=True)

        if not gt_boxes:
            fp += len(filtered)
            empty_frame_fp += len(filtered)
            continue

        if not filtered:
            fn += len(gt_boxes)
            continue

        pred_arr = np.asarray([d[:4] for d in filtered], dtype=np.float32)
        gt_arr = np.asarray(gt_boxes, dtype=np.float32)
        iou_mat = _box_iou_matrix(pred_arr, gt_arr)
        used_gt: set[int] = set()

        for p_idx in range(len(filtered)):
            best_iou = 0.0
            best_g = -1
            for g_idx in range(len(gt_boxes)):
                if g_idx in used_gt:
                    continue
                val = float(iou_mat[p_idx, g_idx])
                if val > best_iou:
                    best_iou = val
                    best_g = g_idx
            if best_g >= 0 and best_iou >= 0.50:
                tp += 1
                used_gt.add(best_g)
                matched_ious.append(best_iou)
            else:
                fp += 1

        fn += len(gt_boxes) - len(used_gt)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-9, precision + recall)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return EvalMetrics(
        name=name,
        ap_50=round(ap_50, 4),
        ap_75=round(ap_75, 4),
        map_50_95=round(map_50_95, 4),
        precision_50=round(precision, 4),
        recall_50=round(recall, 4),
        f1_50=round(f1, 4),
        tp_50=tp,
        fp_50=fp,
        fn_50=fn,
        empty_frame_fp=empty_frame_fp,
        mean_iou_50=round(mean_iou, 4),
        train_seconds=round(train_seconds, 1),
    )


def load_coco_boxes_by_filename(
    ann_path: Path,
    include_score: bool = False,
) -> dict[str, list[Any]]:
    """Load COCO annotations indexed by image filename in xyxy format."""
    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    id_to_name = {int(im["id"]): str(im["file_name"]) for im in payload["images"]}
    by_file: dict[str, list[Any]] = {name: [] for name in id_to_name.values()}

    for ann in payload["annotations"]:
        fname = id_to_name[int(ann["image_id"])]
        x, y, w, h = (float(v) for v in ann["bbox"])
        if include_score:
            score = float(ann.get("score", 0.85))
            by_file[fname].append((x, y, x + w, y + h, score))
        else:
            by_file[fname].append((x, y, x + w, y + h))
    return by_file


def train_and_eval_run(
    run_name: str,
    train_ann_path: Path,
    train_img_dir: Path,
    val_img_dir: Path,
    val_gts: dict[str, list[tuple[float, float, float, float]]],
    epochs: int,
    batch_size: int,
    lr: float,
    score_threshold: float,
    seed: int,
    device: torch.device,
) -> tuple[EvalMetrics, dict[str, Any]]:
    """Train one detector run from identical initialization and evaluate on frozen val_clean."""
    set_seed(seed)
    dataset = CocoBagDataset(train_img_dir, train_ann_path, augment=True)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_fn,
        generator=generator,
    )

    model = build_detector().to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    t0 = time.perf_counter()
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        steps = 0
        for images, targets in loader:
            gpu_images = [img.to(device) for img in images]
            gpu_targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(gpu_images, gpu_targets)
            loss = sum(loss_dict.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            steps += 1
        scheduler.step()
        if epoch in {1, epochs // 2, epochs}:
            print(
                f"  [{run_name}] epoch {epoch:02d}/{epochs} | "
                f"loss={epoch_loss / max(1, steps):.4f} | lr={scheduler.get_last_lr()[0]:.6f}"
            )

    train_seconds = time.perf_counter() - t0

    model.eval()
    preds_by_file: dict[str, list[tuple[float, float, float, float, float]]] = {}
    with torch.no_grad():
        for fname in sorted(val_gts.keys()):
            with Image.open(val_img_dir / fname) as im:
                tensor = (tvf.pil_to_tensor(im.convert("RGB")).float() / 255.0).to(device)
            out = model([tensor])[0]
            boxes = out["boxes"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            preds_by_file[fname] = [
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s))
                for b, s in zip(boxes, scores, strict=False)
                if float(s) >= 0.05
            ]

    metrics = evaluate_predictions(
        name=run_name,
        preds_by_file=preds_by_file,
        gts_by_file=val_gts,
        score_threshold=score_threshold,
        train_seconds=train_seconds,
    )
    return metrics, model.state_dict()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run raw vs cleaned dataset A/B evaluation on frozen val_clean.json."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/dataset"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--score-thr", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[*] Device: {device} ({gpu_name}) | epochs={args.epochs} | seed={args.seed}")

    ann_dir = args.dataset_dir / "annotations"
    train_img_dir = args.dataset_dir / "images" / "train"
    val_img_dir = args.dataset_dir / "images" / "val"

    val_gts = load_coco_boxes_by_filename(ann_dir / "val_clean.json", include_score=False)
    raw_val_preds = load_coco_boxes_by_filename(ann_dir / "raw_pseudo_val.json", include_score=True)

    baseline_heuristic = evaluate_predictions(
        name="Baseline 0 (HSV heuristic)",
        preds_by_file=raw_val_preds,
        gts_by_file=val_gts,
        score_threshold=args.score_thr,
        train_seconds=0.0,
    )

    print("[*] Training Run A on RAW pseudo-labels (pre-cleanup)...")
    run_raw, _ = train_and_eval_run(
        run_name="Run A (raw_pseudo_train)",
        train_ann_path=ann_dir / "raw_pseudo_train.json",
        train_img_dir=train_img_dir,
        val_img_dir=val_img_dir,
        val_gts=val_gts,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        score_threshold=args.score_thr,
        seed=args.seed,
        device=device,
    )

    print("[*] Training Run B on CLEAN manual labels (post-cleanup)...")
    run_clean, clean_state = train_and_eval_run(
        run_name="Run B (train_clean)",
        train_ann_path=ann_dir / "train_clean.json",
        train_img_dir=train_img_dir,
        val_img_dir=val_img_dir,
        val_gts=val_gts,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        score_threshold=args.score_thr,
        seed=args.seed,
        device=device,
    )

    # Save cleaned torchvision checkpoint for optional visual inspection
    ckpt_path = ann_dir / "ab_clean_fasterrcnn_mbv3.pth"
    torch.save(clean_state, ckpt_path)

    rows = [baseline_heuristic, run_raw, run_clean]
    print("\n" + "=" * 98)
    print(
        f"A/B CLEANUP RESULTS ON FROZEN val_clean.json (60 imgs, {sum(len(v) for v in val_gts.values())} GT boxes, score>={args.score_thr:.2f})"
    )
    print("=" * 98)
    print(
        f"{'MODEL':<28} | {'AP@50':>6} | {'AP@75':>6} | {'mAP':>6} | "
        f"{'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FP':>3} | {'FN':>3} | {'EmpFP':>5} | {'IoU':>5}"
    )
    print("-" * 98)
    for r in rows:
        print(
            f"{r.name:<28} | {r.ap_50:>6.3f} | {r.ap_75:>6.3f} | {r.map_50_95:>6.3f} | "
            f"{r.precision_50:>6.3f} | {r.recall_50:>6.3f} | {r.f1_50:>6.3f} | "
            f"{r.fp_50:>3d} | {r.fn_50:>3d} | {r.empty_frame_fp:>5d} | {r.mean_iou_50:>5.3f}"
        )
    print("=" * 98)
    print(
        f"DELTA (Clean vs Raw):  "
        f"AP@50 {run_clean.ap_50 - run_raw.ap_50:+.3f} | "
        f"mAP {run_clean.map_50_95 - run_raw.map_50_95:+.3f} | "
        f"F1 {run_clean.f1_50 - run_raw.f1_50:+.3f} | "
        f"FP {run_clean.fp_50 - run_raw.fp_50:+d} | "
        f"FN {run_clean.fn_50 - run_raw.fn_50:+d}"
    )

    report = {
        "device": gpu_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "score_threshold": args.score_thr,
        "seed": args.seed,
        "results": [asdict(r) for r in rows],
        "delta_clean_vs_raw": {
            "ap_50": round(run_clean.ap_50 - run_raw.ap_50, 4),
            "ap_75": round(run_clean.ap_75 - run_raw.ap_75, 4),
            "map_50_95": round(run_clean.map_50_95 - run_raw.map_50_95, 4),
            "f1_50": round(run_clean.f1_50 - run_raw.f1_50, 4),
            "fp_50": run_clean.fp_50 - run_raw.fp_50,
            "fn_50": run_clean.fn_50 - run_raw.fn_50,
            "empty_frame_fp": run_clean.empty_frame_fp - run_raw.empty_frame_fp,
        },
    }
    report_path = ann_dir / "ab_cleanup_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[+] Saved report to {report_path}")


if __name__ == "__main__":
    main()
