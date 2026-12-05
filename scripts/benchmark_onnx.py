"""CLI script to export RTMDet-tiny to ONNX, verify parity, and benchmark inference."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv.export_onnx import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_ONNX_PATH,
    DEFAULT_WEIGHTS_PATH,
    export_to_onnx,
    run_benchmark,
    verify_onnx_parity,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export trained RTMDet-tiny to ONNX, verify parity, and benchmark runtime"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--skip-export", action="store_true", help="Use existing ONNX file")
    parser.add_argument("--export-only", action="store_true", help="Exit after export/parity check")
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Verify numerical and detection parity against PyTorch MMDetection",
    )
    parser.add_argument("--video", type=Path, default=Path("input.mp4"))
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    print("=" * 72)
    print("        CONVEYOR BAG DETECTION: RTMDET-TINY ONNX EXPORT & BENCHMARK     ")
    print("=" * 72)

    onnx_path: Path = args.onnx_path
    if not args.skip_export:
        print(f"[*] Exporting {args.weights} -> {onnx_path}...")
        onnx_path = export_to_onnx(
            output_path=onnx_path,
            device=args.device,
            config_path=args.config,
            weights_path=args.weights,
        )
        print(
            f"[+] Validated ONNX exported: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)"
        )

    if args.verify_parity:
        print("[*] Verifying PyTorch MMDetection vs ONNX Runtime parity...")
        parity = verify_onnx_parity(
            onnx_path=onnx_path,
            config_path=args.config,
            weights_path=args.weights,
            video_path=args.video if args.video.exists() else None,
        )
        print(json.dumps(parity, indent=2))
        if not (parity["tensor_parity_ok"] and parity["detection_parity_ok"]):
            print("[!] Parity check failed!", file=sys.stderr)
            sys.exit(1)

    if args.export_only:
        print("[+] Done.")
        return

    print(f"[*] Running latency & throughput benchmark ({args.iterations} iterations)...")
    res = run_benchmark(
        iterations=args.iterations,
        warmup_iterations=args.warmup,
        onnx_model_path=onnx_path,
        config_path=args.config,
        weights_path=args.weights,
    )

    hw = res["hardware"]
    py = res["pytorch"]
    ort = res["onnxruntime"]

    print("\n" + "-" * 72)
    print(f"Platform:       {hw['platform']}")
    print(f"Processor:      {hw['processor']}")
    print(f"Device:         {hw['device'].upper()} ({hw['gpu_name']})")
    print(f"ONNX Runtime:   {hw['onnxruntime_version']} | PyTorch: {hw['torch_version']}")
    print(f"Input Tensor:   {res['input_resolution']}")
    print("-" * 72)
    print(f"{'ENGINE':<22} | {'p50 (ms)':<12} | {'p95 (ms)':<12} | {'THROUGHPUT':<12}")
    print("-" * 72)
    if py["available"]:
        print(
            f"{'PyTorch ' + py['device'].upper():<22} | {py['p50_ms']:>8.2f} ms  | {py['p95_ms']:>8.2f} ms  | {py['fps']:>8.1f} FPS"
        )
    else:
        print(f"{'PyTorch':<22} | unavailable ({py.get('reason', 'not installed')})")
    if ort["available"]:
        ort_label = (
            "ONNX Runtime CUDA"
            if "CUDAExecutionProvider" in ort.get("providers", [])
            else "ONNX Runtime CPU"
        )
        print(
            f"{ort_label:<22} | {ort['p50_ms']:>8.2f} ms  | {ort['p95_ms']:>8.2f} ms  | {ort['fps']:>8.1f} FPS"
        )
    else:
        print(f"{'ONNX Runtime':<22} | unavailable ({ort.get('error', 'not installed')})")
    print("-" * 72)
    print(f"[+] Speedup: {res['speedup_factor']}")
    print("=" * 72 + "\n")

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[+] Report saved to {out_p}")


if __name__ == "__main__":
    main()
