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
    p.add_argument("--url-only", action="store_true", default=False, help="Only allow /upscale_url")
    p.add_argument("--tile", type=int, default=0)
    p.add_argument("--tile-pad", type=int, default=10)
    p.add_argument("--pre-pad", type=int, default=0)
    p.add_argument("--fp32", action="store_true", default=False)
    p.add_argument("--gpu-id", type=int, default=None)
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
    # Print what code is actually being executed + what routes are registered.
    try:
        import realesrgan_api_server as srv

        print("[realesrgan_serve] realesrgan_api_server:", getattr(srv, "__file__", "<unknown>"))
    except Exception as e:
        print("[realesrgan_serve] failed to import realesrgan_api_server for debug:", type(e).__name__, str(e))

    app = create_app(
        weights_dir=args.weights_dir,
        max_concurrency=args.max_concurrency,
        gfpgan_model_path=args.gfpgan_model_path,
        facexlib_model_rootpath=args.facexlib_model_rootpath,
        default_model_name=args.default_model_name,
        default_model_path=(args.default_model_path or None),
        default_wdn_model_path=(args.default_wdn_model_path or None),
        url_only=args.url_only,
        tile=args.tile,
        tile_pad=args.tile_pad,
        pre_pad=args.pre_pad,
        fp32=args.fp32,
        gpu_id=args.gpu_id,
        denoise_strength=args.denoise_strength,
        download_timeout=args.download_timeout,
        max_image_bytes=args.max_image_bytes,
    )

    try:
        paths = []
        for r in getattr(app, "routes", []):
            p = getattr(r, "path", None)
            if p:
                paths.append(p)
        print("[realesrgan_serve] registered routes:", sorted(set(paths)))
    except Exception:
        pass
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers, log_level="info")


if __name__ == "__main__":
    main()

