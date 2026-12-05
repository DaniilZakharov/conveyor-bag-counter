"""Train MMDetection 3.x RTMDet-tiny on the cleaned conveyor bag dataset and export best weights."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train RTMDet-tiny on conveyor bag COCO dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/rtmdet_tiny_bag_config.py"),
        help="Path to MMDetection 3.x config file",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("work_dirs/rtmdet_tiny_bag"),
        help="Training output directory",
    )
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=Path("data/models/rtmdet_tiny_bag.pth"),
        help="Destination path for best trained checkpoint",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Base learning rate")
    args = parser.parse_args(argv)

    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(str(args.config))
    cfg.work_dir = str(args.work_dir)
    cfg.train_cfg.max_epochs = args.epochs
    cfg.train_dataloader.batch_size = args.batch_size
    cfg.optim_wrapper.optimizer.lr = args.lr
    cfg.param_scheduler[1].end = args.epochs
    cfg.param_scheduler[1].T_max = max(1, args.epochs - 5)

    runner = Runner.from_cfg(cfg)
    runner.train()

    best_ckpts = sorted(args.work_dir.glob("best_coco_bbox_mAP_50_epoch_*.pth"))
    src_ckpt = best_ckpts[-1] if best_ckpts else args.work_dir / f"epoch_{args.epochs}.pth"

    if not src_ckpt.exists():
        raise FileNotFoundError(f"Expected trained checkpoint not found in {args.work_dir}")

    args.output_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_ckpt, args.output_weights)
    size_mb = args.output_weights.stat().st_size / (1024 * 1024)
    print(
        f"[+] Exported best RTMDet-tiny checkpoint: {src_ckpt} -> {args.output_weights} ({size_mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
