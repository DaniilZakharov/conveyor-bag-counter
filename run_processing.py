"""Script to execute full video processing pipeline and print telemetry analysis."""

import sys
import time
from pathlib import Path

from src.cv.pipeline import VideoPipeline


def main() -> None:
    input_video = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("input.mp4")
    if not input_video.exists():
        input_video = Path("data/uploads/input.mp4")

    output_video = Path("data/outputs/processed_input.mp4")

    if not input_video.exists():
        print("Error: Neither input.mp4 nor data/uploads/input.mp4 found!")
        sys.exit(1)

    print("Initializing VideoPipeline...")
    pipeline = VideoPipeline()

    print(f"Processing {input_video} -> {output_video}...")

    last_print = 0.0

    def progress_callback(
        frame_idx: int,
        total_frames: int,
        fps: float,
        total_count: int,
        anomalies: list,
    ) -> None:
        nonlocal last_print
        now = time.time()
        if now - last_print >= 1.5 or frame_idx >= total_frames - 1:
            last_print = now
            pct = (frame_idx / total_frames) * 100 if total_frames else 0.0
            print(
                f"[{pct:5.1f}%] Frame {frame_idx:5d}/{total_frames} | "
                f"Net Loaded: {total_count:3d} | "
                f"Fwd: {pipeline.counter.forward_count:3d} | "
                f"Rev: {pipeline.counter.reverse_count:2d} | "
                f"State: {pipeline.conveyor_state_detector.state:7s} | "
                f"FPS: {fps:5.1f}"
            )

    start_t = time.time()
    res = pipeline.process_video(
        input_path=input_video,
        output_path=output_video,
        progress_callback=progress_callback,
    )
    elapsed = time.time() - start_t

    print("\n" + "=" * 60)
    print("           VIDEO PROCESSING SUMMARY REPORT           ")
    print("=" * 60)
    print(f"Input file:             {res['input_file']}")
    print(f"Output file:            {res['output_file']}")
    print(f"Total video frames:     {res['total_frames']}")
    print(
        f"Video duration:         {res['duration_sec']:.2f}s ({res['duration_sec'] / 60:.2f} min)"
    )
    print(f"Wall processing time:   {elapsed:.2f}s (Avg FPS: {res['average_fps']:.1f})")
    print("-" * 60)
    print(f"TOTAL NET LOADED BAGS:  {res['total_bag_count']}")
    print(f"Forward Count (+):      {pipeline.counter.forward_count}")
    print(f"Reverse Count (-):      {pipeline.counter.reverse_count}")
    print("Target/Expected Count:  125")
    diff = res["total_bag_count"] - 125
    print(f"Difference:             {'+' if diff > 0 else ''}{diff}")
    print("-" * 60)
    print(f"Truck batches:          {len(res['truck_batches'])}")
    for truck in res["truck_batches"]:
        tid = truck.get("truck_id") if isinstance(truck, dict) else truck.truck_id
        bcount = truck.get("bag_count") if isinstance(truck, dict) else truck.bag_count
        t_start = truck.get("start_time_sec") if isinstance(truck, dict) else truck.start_time_sec
        t_end = truck.get("end_time_sec") if isinstance(truck, dict) else truck.end_time_sec
        t_stat = truck.get("status") if isinstance(truck, dict) else truck.status
        print(f"  * Truck #{tid}: {bcount} bags [{t_start:.1f}s - {t_end:.1f}s] status={t_stat}")
    print(f"Total anomaly events:   {res['total_anomalies_count']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
