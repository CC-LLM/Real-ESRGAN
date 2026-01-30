#!/usr/bin/env python3
"""
Client script to test Real-ESRGAN API server.

Supports:
  - URL-only: POST /upscale_url (server downloads image_url)

Examples:
  # URL-only request (server downloads)
  python test_esrgan.py --image-url https://example.com/cat.jpg --out out.png

  # Control outscale (e.g. 2x / 4x)
  python test_esrgan.py --image-url https://example.com/cat.jpg --out out.png --outscale 2

  # Face enhancement (optional per request)
  python test_esrgan.py --image-url https://example.com/portrait.jpg --out out.png --face-enhance
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Optional

import requests


def _url(base: str, path: str) -> str:
    return base.rstrip("/") + path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=str, default=os.environ.get("ESRGAN_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("ESRGAN_PORT", "18080")))
    p.add_argument("--base-url", type=str, default=None, help="Override full base URL, e.g. http://1.2.3.4:18080")

    p.add_argument("--out", type=str, required=True, help="Output image path (png recommended)")

    p.add_argument("--image-url", type=str, required=True, help="Input image URL (http/https). Server will download.")

    # URL-only mode: server owns all inference knobs; client can only choose face_enhance.
    p.add_argument("--outscale", type=float, default=4.0, help="Upscale factor (e.g. 2, 3, 4).")
    p.add_argument("--face-enhance", action="store_true", default=False)

    p.add_argument("--timeout", type=float, default=300.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_url = args.base_url or f"http://{args.host}:{args.port}"

    # Health check (optional but nice)
    try:
        r = requests.get(_url(base_url, "/health"), timeout=5)
        print("health:", r.status_code, r.text.strip())
    except Exception as e:
        print("health check failed (continuing):", type(e).__name__, str(e))

    payload: Dict[str, Any] = {
        "image_url": args.image_url,
        "outscale": args.outscale,
        "face_enhance": args.face_enhance,
    }
    # Remove nulls to keep request clean
    payload = {k: v for k, v in payload.items() if v is not None}

    resp = requests.post(_url(base_url, "/upscale_url"), json=payload, timeout=args.timeout)
    if resp.status_code != 200:
        print("request failed:", resp.status_code)
        print(resp.text)
        raise SystemExit(1)

    with open(args.out, "wb") as out_f:
        out_f.write(resp.content)
    print("saved:", args.out, f"({len(resp.content)} bytes)")


if __name__ == "__main__":
    main()

