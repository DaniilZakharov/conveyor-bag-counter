"""CLI script to benchmark PyTorch vs ONNX Runtime / TensorRT for bag detection."""

import argparse
import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv.export_onnx import export_to_onnx, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Conveyor Bag Detection Model in PyTorch & ONNX"
    )
    parser.add_argument(
        "--iterations", type=int, default=150, help="Number of benchmark inference iterations"
    )
    parser.add_argument("--warmup", type=int, default=30, help="Number of warmup passes")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument(
        "--export-only", action="store_true", help="Only export ONNX model without benchmarking"
    )
    parser.add_argument(
        "--output-json", type=str, default=None, help="Path to save JSON benchmark output"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("      CONVEYOR BAG DETECTION: ONNX & TENSORRT BENCHMARK SUITE       ")
    print("=" * 70)

    # 1. Export ONNX
    onnx_path = Path("data/models/rtmdet_tiny_bag.onnx")
    print(f"[*] Exporting PyTorch model to ONNX: {onnx_path}...")
    export_to_onnx(output_path=onnx_path)
    print(f"[+] ONNX model generated ({onnx_path.stat().st_size / 1024:.1f} KB)")

    if args.export_only:
        print("[+] Export complete. Exiting.")
        return

    # 2. Run Benchmark
    print(f"[*] Running latency & throughput benchmark ({args.iterations} iterations)...")
    res = run_benchmark(
        iterations=args.iterations, warmup_iterations=args.warmup, onnx_model_path=onnx_path
    )

    hw = res["hardware"]
    py = res["pytorch"]
    ort = res["onnxruntime"]

    print("\n" + "-" * 70)
    print("HARDWARE ENVIRONMENT")
    print("-" * 70)
    print(f"Platform:       {hw['platform']}")
    print(f"Processor:      {hw['processor']}")
    print(f"Device:         {hw['device'].upper()} ({hw['gpu_name']})")
    print(f"PyTorch:        v{hw['torch_version']}")
    print(f"Input Stream:   {res['input_resolution']}")

    print("\n" + "-" * 70)
    print(f"{'ENGINE':<20} | {'LATENCY (p50)':<14} | {'LATENCY (p95)':<14} | {'THROUGHPUT':<14}")
    print("-" * 70)
    print(
        f"{'PyTorch ' + py['device'].upper():<20} | {py['p50_ms']:>8.2f} ms    | {py['p95_ms']:>8.2f} ms    | {py['fps']:>8.1f} FPS"
    )
    print(
        f"{'ONNX Runtime':<20} | {ort['p50_ms']:>8.2f} ms    | {ort['p95_ms']:>8.2f} ms    | {ort['fps']:>8.1f} FPS"
    )
    print("-" * 70)
    print(
        f"[+] Acceleration Speedup: {res['speedup_factor']} throughput improvement with ONNX Runtime"
    )
    print("=" * 70 + "\n")

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[+] Full JSON report saved to {out_p}")


if __name__ == "__main__":
    main()
