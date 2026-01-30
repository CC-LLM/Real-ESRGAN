"""
Server launcher for Real-ESRGAN.

Mirrors cache-dit's server launcher style (args + uvicorn.run).
"""

from __future__ import annotations

import argparse
import os

import uvicorn

from realesrgan_api_server import create_app, _default_weights_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--weights-dir", type=str, default=_default_weights_dir())
    p.add_argument("--max-concurrency", type=int, default=1)
    p.add_argument(
        "--gfpgan-model-path",
        type=str,
        default="/nas/zhoubian/models/GFPGAN/GFPGANv1.3.pth",
    )
    p.add_argument(
        "--facexlib-model-rootpath",
        type=str,
        default="/nas/zhoubian/models/facexlib",
        help="Directory containing facexlib weights (detection_Resnet50_Final.pth, parsing_parsenet.pth).",
    )
    p.add_argument("--url-only", action="store_true", default=True, help="Only allow /upscale_url")
    p.add_argument("--tile", type=int, default=0)
    p.add_argument("--tile-pad", type=int, default=10)
    p.add_argument("--pre-pad", type=int, default=0)
    p.add_argument("--fp32", action="store_true", default=False)
    p.add_argument("--gpu-id", type=int, default=None)
    p.add_argument("--outscale", type=float, default=4.0)
    p.add_argument("--denoise-strength", type=float, default=0.5)
    p.add_argument("--download-timeout", type=float, default=20.0)
    p.add_argument("--max-image-bytes", type=int, default=20 * 1024 * 1024)
    p.add_argument(
        "--default-model-name",
        type=str,
        default="RealESRGAN_x4plus",
        help="Default model_name when request doesn't specify it",
    )
    p.add_argument(
        "--default-model-path",
        type=str,
        default="",
        help="Optional default model_path (must exist locally). Overrides weights-dir lookup.",
    )
    p.add_argument(
        "--default-wdn-model-path",
        type=str,
        default="",
        help="Optional default wdn model_path for realesr-general-x4v3 (must exist locally).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Pass server-only knobs to the app via env (single source of truth = CLI args).
    # The API server reads these to enforce URL-only and keep client inputs minimal.
    os.environ["REALESRGAN_URL_ONLY"] = "1" if args.url_only else "0"
    os.environ["REALESRGAN_TILE"] = str(args.tile)
    os.environ["REALESRGAN_TILE_PAD"] = str(args.tile_pad)
    os.environ["REALESRGAN_PRE_PAD"] = str(args.pre_pad)
    os.environ["REALESRGAN_FP32"] = "1" if args.fp32 else "0"
    os.environ["REALESRGAN_GPU_ID"] = "" if args.gpu_id is None else str(args.gpu_id)
    os.environ["REALESRGAN_OUTSCALE"] = str(args.outscale)
    os.environ["REALESRGAN_DENOISE_STRENGTH"] = str(args.denoise_strength)
    os.environ["REALESRGAN_DOWNLOAD_TIMEOUT"] = str(args.download_timeout)
    os.environ["REALESRGAN_MAX_IMAGE_BYTES"] = str(args.max_image_bytes)

    app = create_app(
        weights_dir=args.weights_dir,
        max_concurrency=args.max_concurrency,
        gfpgan_model_path=args.gfpgan_model_path,
        facexlib_model_rootpath=args.facexlib_model_rootpath,
        default_model_name=args.default_model_name,
        default_model_path=(args.default_model_path or None),
        default_wdn_model_path=(args.default_wdn_model_path or None),
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers, log_level="info")


if __name__ == "__main__":
    main()

