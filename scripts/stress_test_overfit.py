"""OOD overfitting stress-test for trained MMDetection RTMDet-tiny on unseen val segment (422..600s).

Runs two complementary evaluations:
  1. Quantitative OOD benchmark on all 60 frames of val_clean.json across 7 regimes
     (clean, dark_noise, overexposed_blur, crop_shift, rotate_15deg, hflip, bg_shortcut_paste).
  2. Visual 40-second stress video (data/outputs/stress_test_rtmdet.mp4) from unseen val frames
     (422..462s) showing live RTMDet-tiny detections across 4 distortion regimes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_dataset_cleanup_ab import (  # noqa: E402
    compute_coco_ap,
    load_coco_boxes_by_filename,
)
from src.cv.base import Detection  # noqa: E402
from src.cv.detector import MMDetectionDetector  # noqa: E402
from src.cv.encoder import FFmpegVideoEncoder  # noqa: E402

BBoxXYXY = tuple[float, float, float, float]
PredBox = tuple[float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class RegimeMetrics:
    """Detection metrics for one OOD stress regime on val_clean.json."""

    regime: str
    gt_boxes: int
    ap_50: float
    precision_50: float
    recall_50: float
    f1_50: float
    tp_50: int
    fp_50: int
    fn_50: int
    mean_conf: float
    extra_note: str = ""


def _iou(a: BBoxXYXY, b: BBoxXYXY) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _apply_dark_noise(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    dark = frame.astype(np.float32) * 0.45
    noise = rng.normal(0.0, 18.0, size=frame.shape).astype(np.float32)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def _apply_overexposed_blur(frame: np.ndarray) -> np.ndarray:
    bright = np.clip(frame.astype(np.float32) * 1.45 + 25.0, 0, 255).astype(np.uint8)
    kernel = np.zeros((9, 9), dtype=np.float32)
    np.fill_diagonal(kernel, 1.0 / 9.0)
    return cv2.filter2D(bright, -1, kernel)


def _apply_crop_shift(
    frame: np.ndarray,
    boxes: Sequence[BBoxXYXY],
) -> tuple[np.ndarray, list[BBoxXYXY]]:
    h, w = frame.shape[:2]
    cx1, cy1, cx2, cy2 = 40, 25, 520, 295  # 480x270 (75% crop shifted off-center)
    cropped = frame[cy1:cy2, cx1:cx2]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    sx = w / float(cx2 - cx1)
    sy = h / float(cy2 - cy1)
    new_boxes: list[BBoxXYXY] = []
    for x1, y1, x2, y2 in boxes:
        orig_area = max(1.0, (x2 - x1) * (y2 - y1))
        nx1 = max(0.0, min(float(cx2 - cx1), x1 - cx1))
        ny1 = max(0.0, min(float(cy2 - cy1), y1 - cy1))
        nx2 = max(0.0, min(float(cx2 - cx1), x2 - cx1))
        ny2 = max(0.0, min(float(cy2 - cy1), y2 - cy1))
        kept_area = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)
        if kept_area / orig_area >= 0.50 and (nx2 - nx1) >= 10.0 and (ny2 - ny1) >= 10.0:
            new_boxes.append((nx1 * sx, ny1 * sy, nx2 * sx, ny2 * sy))
    return resized, new_boxes


def _apply_rotate(
    frame: np.ndarray,
    boxes: Sequence[BBoxXYXY],
    angle_deg: float = 15.0,
) -> tuple[np.ndarray, list[BBoxXYXY]]:
    h, w = frame.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(frame, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    new_boxes: list[BBoxXYXY] = []
    for x1, y1, x2, y2 in boxes:
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]])
        trans = corners @ mat.T
        rx1 = float(np.clip(np.min(trans[:, 0]), 0.0, float(w)))
        ry1 = float(np.clip(np.min(trans[:, 1]), 0.0, float(h)))
        rx2 = float(np.clip(np.max(trans[:, 0]), 0.0, float(w)))
        ry2 = float(np.clip(np.max(trans[:, 1]), 0.0, float(h)))
        if (rx2 - rx1) >= 12.0 and (ry2 - ry1) >= 12.0:
            new_boxes.append((rx1, ry1, rx2, ry2))
    return rotated, new_boxes


def _apply_hflip(
    frame: np.ndarray,
    boxes: Sequence[BBoxXYXY],
) -> tuple[np.ndarray, list[BBoxXYXY]]:
    w = float(frame.shape[1])
    flipped = cv2.flip(frame, 1)
    new_boxes = [(w - x2, y1, w - x1, y2) for x1, y1, x2, y2 in boxes]
    return flipped, new_boxes


def _apply_bg_paste(
    frame: np.ndarray,
    boxes: Sequence[BBoxXYXY],
    fallback_patch: np.ndarray,
    dst_x: int = 440,
    dst_y: int = 140,
) -> tuple[np.ndarray, list[BBoxXYXY], BBoxXYXY]:
    """Paste a real bag patch onto the off-conveyor right wall to test background shortcutting."""
    out = frame.copy()
    h, w = out.shape[:2]

    patch = fallback_patch
    best_area = 0.0
    for x1, y1, x2, y2 in boxes:
        bw, bh = int(x2 - x1), int(y2 - y1)
        area = float(bw * bh)
        if 55 <= bw <= 165 and 45 <= bh <= 130 and area > best_area:
            crop = frame[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))]
            if crop.size > 0:
                patch = crop
                best_area = area

    ph, pw = patch.shape[:2]
    px1 = max(0, min(w - pw, dst_x))
    py1 = max(0, min(h - ph, dst_y))
    px2, py2 = px1 + pw, py1 + ph
    out[py1:py2, px1:px2] = patch

    pasted_box: BBoxXYXY = (float(px1), float(py1), float(px2), float(py2))
    return out, [*boxes, pasted_box], pasted_box


def _evaluate_regime(
    regime: str,
    preds_by_file: dict[str, list[PredBox]],
    gts_by_file: dict[str, list[BBoxXYXY]],
    score_thr: float,
    extra_note: str = "",
) -> RegimeMetrics:
    ap_50 = compute_coco_ap(preds_by_file, gts_by_file, iou_threshold=0.50)

    tp = 0
    fp = 0
    fn = 0
    confs: list[float] = []
    total_gt = sum(len(v) for v in gts_by_file.values())

    for fname, gt_boxes in gts_by_file.items():
        filtered = [d for d in preds_by_file.get(fname, []) if d[4] >= score_thr]
        filtered.sort(key=lambda d: d[4], reverse=True)
        used_gt: set[int] = set()
        for det in filtered:
            confs.append(det[4])
            best_i, best_g = 0.0, -1
            for g_idx, gt in enumerate(gt_boxes):
                if g_idx in used_gt:
                    continue
                v = _iou(det[:4], gt)
                if v > best_i:
                    best_i, best_g = v, g_idx
            if best_g >= 0 and best_i >= 0.50:
                tp += 1
                used_gt.add(best_g)
            else:
                fp += 1
        fn += len(gt_boxes) - len(used_gt)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    mean_conf = float(np.mean(confs)) if confs else 0.0

    return RegimeMetrics(
        regime=regime,
        gt_boxes=total_gt,
        ap_50=round(ap_50, 4),
        precision_50=round(prec, 4),
        recall_50=round(rec, 4),
        f1_50=round(f1, 4),
        tp_50=tp,
        fp_50=fp,
        fn_50=fn,
        mean_conf=round(mean_conf, 3),
        extra_note=extra_note,
    )


def _detect_raw_and_filtered(
    detector: MMDetectionDetector,
    frame: np.ndarray,
    frame_idx: int,
) -> list[PredBox]:
    """Run RTMDet-tiny at low score floor (0.05) for AP@50 plus nested-duplicate suppression."""
    from mmdet.apis import inference_detector

    result = inference_detector(detector.model, frame)
    pred = result.pred_instances
    bboxes = pred.bboxes.cpu().numpy()
    scores = pred.scores.cpu().numpy()

    dets = [
        Detection(
            x1=float(b[0]),
            y1=float(b[1]),
            x2=float(b[2]),
            y2=float(b[3]),
            confidence=float(s),
            class_id=0,
            class_name="bag",
        )
        for b, s in zip(bboxes, scores, strict=False)
        if float(s) >= 0.05
    ]
    # Apply nested suppression only on detections above operating threshold so AP ranking stays intact
    high = detector._suppress_nested_duplicates(
        [d for d in dets if d.confidence >= detector.confidence_threshold]
    )
    low = [d for d in dets if d.confidence < detector.confidence_threshold]
    return [(d.x1, d.y1, d.x2, d.y2, d.confidence) for d in [*high, *low]]


def _draw_stress_overlay(
    frame: np.ndarray,
    detections: Sequence[Detection],
    banner_title: str,
    timestamp_sec: float,
    highlight_box: BBoxXYXY | None = None,
) -> np.ndarray:
    """Render clean bounding boxes, confidence scores, and stress regime HUD."""
    out = frame.copy()
    h, w = out.shape[:2]

    if highlight_box is not None:
        hx1, hy1, hx2, hy2 = (int(v) for v in highlight_box)
        cv2.rectangle(out, (hx1, hy1), (hx2, hy2), (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(
            out,
            "PASTED BAG (OFF-BELT)",
            (max(4, hx1 - 15), max(14, hy1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        color = (80, 235, 110) if det.confidence >= 0.60 else (0, 185, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"bag {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, max(th + 6, y1)), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 3, max(th + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (10, 10, 10),
            1,
            cv2.LINE_AA,
        )

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 34), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    hud = f"STRESS TEST: {banner_title} | dets={len(detections)} | t={timestamp_sec:.1f}s"
    cv2.putText(out, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
    return out


def _extract_reference_bag_patch(
    val_img_dir: Path,
    val_gts: dict[str, list[BBoxXYXY]],
) -> np.ndarray:
    """Grab one clean mid-belt bag patch from val_clean.json for off-belt copy-paste testing."""
    for fname, boxes in sorted(val_gts.items()):
        img = cv2.imread(str(val_img_dir / fname))
        if img is None:
            continue
        for x1, y1, x2, y2 in boxes:
            bw, bh = int(x2 - x1), int(y2 - y1)
            cy = 0.5 * (y1 + y2)
            if 170 <= cy <= 250 and 85 <= bw <= 135 and 65 <= bh <= 105:
                return img[int(y1) : int(y2), int(x1) : int(x2)].copy()
    raise RuntimeError("Could not find a clean mid-belt reference bag patch in val_clean.json")


def render_stress_video(
    detector: MMDetectionDetector,
    video_path: Path,
    output_path: Path,
    ref_patch: np.ndarray,
    start_sec: float = 422.0,
    segment_sec: float = 10.0,
) -> Path:
    """Render a 40-second visual stress video from unseen val frames (422..462s)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = int(start_sec * fps)
    seg_frames = int(segment_sec * fps)
    total_target = seg_frames * 4

    rng = np.random.default_rng(123)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Stream sequentially to start_frame to avoid H.264 seek drift
    frame_idx = 0
    while frame_idx < start_frame:
        ret, _ = cap.read()
        if not ret:
            break
        frame_idx += 1

    with FFmpegVideoEncoder(output_path=output_path, width=width, height=height, fps=fps) as enc:
        for rel_idx in range(total_target):
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            ts = (start_frame + rel_idx) / fps
            seg = rel_idx // seg_frames
            highlight_box: BBoxXYXY | None = None

            if seg == 0:
                title = "1/4 DARK + ISO NOISE + BLUR"
                distorted = _apply_dark_noise(frame, rng)
                distorted = cv2.GaussianBlur(distorted, (5, 5), 0)
            elif seg == 1:
                title = "2/4 CROP 75% + ROTATE +15 DEG"
                cropped, _ = _apply_crop_shift(frame, [])
                distorted, _ = _apply_rotate(cropped, [], angle_deg=15.0)
            elif seg == 2:
                title = "3/4 HORIZONTAL MIRROR (HFLIP)"
                distorted, _ = _apply_hflip(frame, [])
            else:
                title = "4/4 OFF-BELT BG SHORTCUT (PASTED BAG)"
                # Move the pasted bag smoothly up the right yellow wall (x=430..480, y=230->70)
                frac = (rel_idx % seg_frames) / max(1.0, float(seg_frames - 1))
                dst_x = int(420 + 60 * frac)
                dst_y = int(230 - 150 * frac)
                distorted, _, highlight_box = _apply_bg_paste(
                    frame, [], fallback_patch=ref_patch, dst_x=dst_x, dst_y=dst_y
                )

            batch = detector.detect(distorted, start_frame + rel_idx, ts)
            annotated = _draw_stress_overlay(
                distorted, batch.detections, title, ts, highlight_box=highlight_box
            )
            enc.write_frame(annotated)

    cap.release()
    return output_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run OOD overfitting stress-test on RTMDet-tiny.")
    parser.add_argument("--config", type=Path, default=Path("config/rtmdet_tiny_bag_config.py"))
    parser.add_argument("--weights", type=Path, default=Path("data/models/rtmdet_tiny_bag.pth"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/dataset"))
    parser.add_argument("--video", type=Path, default=Path("input.mp4"))
    parser.add_argument(
        "--output-video", type=Path, default=Path("data/outputs/stress_test_rtmdet.mp4")
    )
    parser.add_argument("--score-thr", type=float, default=0.40)
    args = parser.parse_args(argv)

    detector = MMDetectionDetector(
        config_path=args.config,
        weights_path=args.weights,
        confidence_threshold=args.score_thr,
        device="cuda",
    )
    detector.load_model()

    val_img_dir = args.dataset_dir / "images" / "val"
    ann_dir = args.dataset_dir / "annotations"
    val_gts_raw = load_coco_boxes_by_filename(ann_dir / "val_clean.json", include_score=False)
    val_gts: dict[str, list[BBoxXYXY]] = {
        k: [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in v]
        for k, v in val_gts_raw.items()
    }
    ref_patch = _extract_reference_bag_patch(val_img_dir, val_gts)

    val_frames: dict[str, np.ndarray] = {}
    for fname in sorted(val_gts.keys()):
        img = cv2.imread(str(val_img_dir / fname))
        if img is not None:
            val_frames[fname] = img

    rng = np.random.default_rng(42)
    regimes = [
        "clean",
        "dark_noise",
        "overexposed_blur",
        "crop_shift",
        "rotate_15deg",
        "hflip",
        "bg_shortcut_paste",
    ]
    results: list[RegimeMetrics] = []

    for regime in regimes:
        preds_by_file: dict[str, list[PredBox]] = {}
        gts_eval: dict[str, list[BBoxXYXY]] = {}
        pasted_hits = 0
        pasted_total = 0

        for idx, fname in enumerate(sorted(val_frames.keys())):
            img = val_frames[fname]
            gt = val_gts[fname]

            if regime == "clean":
                t_img, t_gt = img, list(gt)
            elif regime == "dark_noise":
                t_img, t_gt = _apply_dark_noise(img, rng), list(gt)
            elif regime == "overexposed_blur":
                t_img, t_gt = _apply_overexposed_blur(img), list(gt)
            elif regime == "crop_shift":
                t_img, t_gt = _apply_crop_shift(img, gt)
            elif regime == "rotate_15deg":
                t_img, t_gt = _apply_rotate(img, gt, angle_deg=15.0)
            elif regime == "hflip":
                t_img, t_gt = _apply_hflip(img, gt)
            else:
                t_img, t_gt, pasted_box = _apply_bg_paste(img, gt, fallback_patch=ref_patch)
                pasted_total += 1
                preds = _detect_raw_and_filtered(detector, t_img, idx)
                preds_by_file[fname] = preds
                gts_eval[fname] = t_gt
                if any(d[4] >= args.score_thr and _iou(d[:4], pasted_box) >= 0.50 for d in preds):
                    pasted_hits += 1
                continue

            preds_by_file[fname] = _detect_raw_and_filtered(detector, t_img, idx)
            gts_eval[fname] = t_gt

        note = (
            f"off_belt_pasted_recall={pasted_hits}/{pasted_total} ({100.0 * pasted_hits / max(1, pasted_total):.1f}%)"
            if regime == "bg_shortcut_paste"
            else ""
        )
        results.append(
            _evaluate_regime(
                regime, preds_by_file, gts_eval, score_thr=args.score_thr, extra_note=note
            )
        )

    print("\n" + "=" * 104)
    print(
        f"OOD OVERFITTING STRESS TEST ON val_clean.json (60 unseen frames, score>={args.score_thr:.2f})"
    )
    print("=" * 104)
    print(
        f"{'REGIME':<20} | {'GT':>3} | {'AP@50':>6} | {'Prec':>6} | {'Rec':>6} | "
        f"{'F1':>6} | {'FP':>3} | {'FN':>3} | {'Conf':>5} | NOTE"
    )
    print("-" * 104)
    for r in results:
        print(
            f"{r.regime:<20} | {r.gt_boxes:>3d} | {r.ap_50:>6.3f} | {r.precision_50:>6.3f} | "
            f"{r.recall_50:>6.3f} | {r.f1_50:>6.3f} | {r.fp_50:>3d} | {r.fn_50:>3d} | "
            f"{r.mean_conf:>5.3f} | {r.extra_note}"
        )
    print("=" * 104)

    report_path = ann_dir / "stress_test_results.json"
    report_path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    print(f"[+] Saved stress test JSON: {report_path}")

    print(f"[*] Rendering 40-second visual stress video -> {args.output_video}...")
    out_vid = render_stress_video(detector, args.video, args.output_video, ref_patch=ref_patch)
    size_mb = out_vid.stat().st_size / (1024 * 1024)
    print(f"[+] Stress test video ready: {out_vid} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
