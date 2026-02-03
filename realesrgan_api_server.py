"""
Real-ESRGAN FastAPI server.

Design goals:
- Small footprint: do NOT auto-download model weights into container layer.
- Weights should live on mounted storage (e.g. /nas/zhoubian/models/Real-ESRGAN/weights).
- face_enhance is per-request and optional; if GFPGAN deps/weights are missing, return a clear error.

API style intentionally mirrors cache-dit/sglang servers in this repo:
- /health
- /get_model_info
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
import logging
import requests

from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils import img2tensor, tensor2img
from facexlib.utils.face_restoration_helper import FaceRestoreHelper
from realesrgan import RealESRGANer
from realesrgan.archs.srvgg_arch import SRVGGNetCompact
from torchvision.transforms.functional import normalize


logger = logging.getLogger("realesrgan.api")
if not logger.handlers:
    logging.basicConfig(
        level=os.environ.get("REALESRGAN_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

SUPPORTED_MODELS: Dict[str, Dict[str, Any]] = {
    "RealESRGAN_x4plus": {
        "netscale": 4,
        "arch": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4
        ),
        "files": ["RealESRGAN_x4plus.pth"],
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        ],
    },
    "RealESRNet_x4plus": {
        "netscale": 4,
        "arch": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4
        ),
        "files": ["RealESRNet_x4plus.pth"],
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth"
        ],
    },
    "RealESRGAN_x4plus_anime_6B": {
        "netscale": 4,
        "arch": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4
        ),
        "files": ["RealESRGAN_x4plus_anime_6B.pth"],
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
        ],
    },
    "RealESRGAN_x2plus": {
        "netscale": 2,
        "arch": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2
        ),
        "files": ["RealESRGAN_x2plus.pth"],
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
        ],
    },
    "realesr-animevideov3": {
        "netscale": 4,
        "arch": lambda: SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type="prelu"
        ),
        "files": ["realesr-animevideov3.pth"],
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
        ],
    },
    # Note: realesr-general-x4v3 uses DNI between two weights. We keep it supported.
    "realesr-general-x4v3": {
        "netscale": 4,
        "arch": lambda: SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"
        ),
        "files": ["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"],
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        ],
    },
}


def _default_weights_dir() -> str:
    # Prefer mounted path.
    cand = "/nas/zhoubian/models/Real-ESRGAN/weights"
    if os.path.isdir(cand):
        return cand
    # Fallback: repo local weights.
    return "/nas/zhoubian/Real-ESRGAN/weights"


def _require_file(path: str, hint: str) -> None:
    if not os.path.isfile(path):
        raise HTTPException(status_code=400, detail=hint)


def _imdecode(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="Failed to decode image bytes.")
    return img


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode output image.")
    return buf.tobytes()

def _encode_image(img: np.ndarray, output_path: str) -> bytes:
    ext = os.path.splitext(output_path)[1].lower().lstrip(".")
    if ext in ("", None):
        ext = "png"
    if ext == "jpeg":
        ext = "jpg"
    if ext not in ("png", "jpg", "webp"):
        # keep safe defaults
        ext = "png"
    ok, buf = cv2.imencode(f".{ext}", img)
    if not ok:
        raise HTTPException(status_code=500, detail=f"Failed to encode output image as {ext}.")
    return buf.tobytes()

def _validate_local_path(path: str, kind: str) -> str:
    if not os.path.isabs(path):
        raise HTTPException(status_code=400, detail=f"{kind} must be an absolute path")
    norm = os.path.realpath(path)
    return norm

def _read_local_bytes(path: str) -> bytes:
    path = _validate_local_path(path, "image_path")
    if not os.path.isfile(path):
        raise HTTPException(status_code=400, detail={"error": "image_path not found", "path": path})
    with open(path, "rb") as f:
        return f.read()

def _load_image_bytes_from_input(
    image_input: str,
    *,
    download_timeout_s: float,
    max_bytes: int,
) -> bytes:
    s = image_input.strip()
    if s.startswith("data:image/"):
        try:
            _, b64 = s.split(",", 1)
            return base64.b64decode(b64, validate=False)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid data URI: {type(e).__name__}: {e}")

    if s.startswith(("http://", "https://")):
        # Use requests for better TLS/proxy handling
        try:
            r = requests.get(s, timeout=download_timeout_s, stream=True)
            r.raise_for_status()
            data = b""
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                data += chunk
                if len(data) > max_bytes:
                    raise HTTPException(status_code=413, detail={"error": "image too large", "max_bytes": max_bytes})
            return data
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to download image_url: {type(e).__name__}: {e}")

    # Heuristic: raw base64 (no data: prefix)
    if len(s) > 100 and ("/" in s or "+" in s or "=" in s):
        try:
            return base64.b64decode(s, validate=False)
        except Exception:
            # Fall through to local path
            pass

    # local path
    return _read_local_bytes(s)


def _download_image_bytes(url: str, timeout_s: float, max_bytes: int) -> bytes:
    if not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="image_url must start with http:// or https://")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Real-ESRGAN-API/1.0 (+python urllib)",
            "Accept": "image/*,*/*;q=0.8",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            # best-effort size guard
            clen = resp.headers.get("Content-Length")
            if clen is not None:
                try:
                    if int(clen) > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail={
                                "error": "image too large",
                                "content_length": int(clen),
                                "max_bytes": max_bytes,
                            },
                        )
                except ValueError:
                    pass
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail={"error": "image too large", "max_bytes": max_bytes},
                )
            return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download image_url: {type(e).__name__}: {e}")


@dataclass(frozen=True)
class _Timing:
    download_ms: float
    decode_ms: float
    infer_ms: float
    encode_ms: float
    total_ms: float


def _ms(dt_s: float) -> float:
    return round(dt_s * 1000.0, 2)


def _timing_headers(t: _Timing) -> Dict[str, str]:
    return {
        "X-ESRGAN-Time-Download-ms": str(t.download_ms),
        "X-ESRGAN-Time-Decode-ms": str(t.decode_ms),
        "X-ESRGAN-Time-Infer-ms": str(t.infer_ms),
        "X-ESRGAN-Time-Encode-ms": str(t.encode_ms),
        "X-ESRGAN-Time-Total-ms": str(t.total_ms),
    }


@dataclass(frozen=True)
class _UpsamplerKey:
    model_name: str
    denoise_strength: float
    tile: int
    tile_pad: int
    pre_pad: int
    fp32: bool
    gpu_id: Optional[int]


class RealESRGANManager:
    def __init__(
        self,
        weights_dir: str,
        facexlib_model_rootpath: str,
        default_model_name: str = "RealESRGAN_x4plus",
        default_model_path: Optional[str] = None,
        default_wdn_model_path: Optional[str] = None,
    ):
        self.weights_dir = weights_dir
        self.facexlib_model_rootpath = facexlib_model_rootpath
        self.default_model_name = default_model_name
        self.default_model_path = default_model_path
        self.default_wdn_model_path = default_wdn_model_path
        self._upsamplers: Dict[_UpsamplerKey, RealESRGANer] = {}
        self._face_enhancers: Dict[_FaceEnhancerKey, _SafeGFPGANer] = {}

    def get_model_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"weights_dir": self.weights_dir, "models": {}}
        for name, meta in SUPPORTED_MODELS.items():
            files = meta["files"]
            paths = [os.path.join(self.weights_dir, f) for f in files]
            info["models"][name] = {
                "required_files": files,
                "present": {f: os.path.isfile(p) for f, p in zip(files, paths)},
                "urls": meta["urls"],
            }
        return info

    def _resolve_model_path(
        self,
        model_name: str,
        denoise_strength: float,
        override_model_path: Optional[str] = None,
        override_wdn_model_path: Optional[str] = None,
    ) -> Tuple[Any, Any, Optional[list]]:
        if model_name not in SUPPORTED_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported model_name '{model_name}'. Supported: {', '.join(SUPPORTED_MODELS.keys())}",
            )

        meta = SUPPORTED_MODELS[model_name]
        files = meta["files"]
        urls = meta["urls"]

        # If caller provides explicit model_path(s), we use them and DO NOT download.
        if override_model_path:
            _require_file(
                override_model_path,
                hint={
                    "error": "model_path does not exist",
                    "model_path": override_model_path,
                },
            )
            if model_name == "realesr-general-x4v3":
                if not override_wdn_model_path:
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": "realesr-general-x4v3 requires wdn_model_path when model_path is overridden",
                            "model_path": override_model_path,
                            "wdn_model_path": None,
                        },
                    )
                _require_file(
                    override_wdn_model_path,
                    hint={
                        "error": "wdn_model_path does not exist",
                        "wdn_model_path": override_wdn_model_path,
                    },
                )
                model_path: Any = [override_model_path, override_wdn_model_path]
            else:
                model_path = override_model_path
        else:
            paths = [os.path.join(self.weights_dir, f) for f in files]
            missing = [f for f, p in zip(files, paths) if not os.path.isfile(p)]
            if missing:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "Missing model weights",
                        "weights_dir": self.weights_dir,
                        "missing_files": missing,
                        "download_urls": urls,
                        "note": "Download weights to weights_dir (mounted storage). Server will not auto-download.",
                    },
                )
            model_path = paths[0] if len(paths) == 1 else paths

        # DNI handling for realesr-general-x4v3
        dni_weight = None
        if model_name == "realesr-general-x4v3" and denoise_strength != 1:
            dni_weight = [float(denoise_strength), 1.0 - float(denoise_strength)]
        return meta, model_path, dni_weight

    def _get_upsampler(
        self,
        model_name: str,
        model_path: Optional[str],
        wdn_model_path: Optional[str],
        denoise_strength: float,
        tile: int,
        tile_pad: int,
        pre_pad: int,
        fp32: bool,
        gpu_id: Optional[int],
    ) -> RealESRGANer:
        key = _UpsamplerKey(
            model_name=model_name,
            denoise_strength=float(denoise_strength),
            tile=int(tile),
            tile_pad=int(tile_pad),
            pre_pad=int(pre_pad),
            fp32=bool(fp32),
            gpu_id=gpu_id,
        )
        if key in self._upsamplers:
            return self._upsamplers[key]

        meta, resolved_model_path, dni_weight = self._resolve_model_path(
            model_name,
            denoise_strength,
            override_model_path=model_path,
            override_wdn_model_path=wdn_model_path,
        )
        model = meta["arch"]()

        upsampler = RealESRGANer(
            scale=int(meta["netscale"]),
            model_path=resolved_model_path,
            dni_weight=dni_weight,
            model=model,
            tile=int(tile),
            tile_pad=int(tile_pad),
            pre_pad=int(pre_pad),
            half=not bool(fp32),
            gpu_id=gpu_id,
        )
        self._upsamplers[key] = upsampler
        return upsampler

    def enhance(
        self,
        image: np.ndarray,
        model_name: Optional[str],
        model_path: Optional[str],
        wdn_model_path: Optional[str],
        outscale: float,
        denoise_strength: float,
        tile: int,
        tile_pad: int,
        pre_pad: int,
        fp32: bool,
        gpu_id: Optional[int],
        face_enhance: bool,
        gfpgan_model_path: str,
    ) -> np.ndarray:
        model_name = model_name or self.default_model_name
        if not model_path:
            model_path = self.default_model_path
        if not wdn_model_path:
            wdn_model_path = self.default_wdn_model_path

        upsampler = self._get_upsampler(
            model_name=model_name,
            model_path=model_path,
            wdn_model_path=wdn_model_path,
            denoise_strength=denoise_strength,
            tile=tile,
            tile_pad=tile_pad,
            pre_pad=pre_pad,
            fp32=fp32,
            gpu_id=gpu_id,
        )

        if not face_enhance:
            output, _ = upsampler.enhance(image, outscale=float(outscale))
            return output

        # Face enhancement path (NO auto-download)
        key = _FaceEnhancerKey(
            gfpgan_model_path=gfpgan_model_path,
            facexlib_model_rootpath=self.facexlib_model_rootpath,
            upscale=float(outscale),
            gpu_id=gpu_id,
        )
        if key not in self._face_enhancers:
            device = None
            if gpu_id is not None:
                device = f"cuda:{int(gpu_id)}"
            self._face_enhancers[key] = _SafeGFPGANer(
                model_path=gfpgan_model_path,
                facexlib_model_rootpath=self.facexlib_model_rootpath,
                upscale=float(outscale),
                bg_upsampler=upsampler,
                device=device,
            )
        return self._face_enhancers[key].enhance(image, only_center_face=False, paste_back=True)


def _default_facexlib_rootpath() -> str:
    # Prefer mounted storage.
    cand = "/nas/zhoubian/models/facexlib"
    if os.path.isdir(cand):
        return cand
    # Fallback to repo-local (may bloat container if downloads happen).
    return "/nas/zhoubian/Real-ESRGAN/gfpgan/weights"


def _require_facexlib_models(model_rootpath: str) -> None:
    # These are the two files you saw being downloaded.
    det = os.path.join(model_rootpath, "detection_Resnet50_Final.pth")
    parse = os.path.join(model_rootpath, "parsing_parsenet.pth")
    missing = [p for p in [det, parse] if not os.path.isfile(p)]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Missing facexlib weights required for face_enhance",
                "facexlib_model_rootpath": model_rootpath,
                "missing_files": missing,
                "download_urls": [
                    "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
                    "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
                ],
                "note": "Download these files into facexlib_model_rootpath. Server will not auto-download.",
            },
        )


@dataclass(frozen=True)
class _FaceEnhancerKey:
    gfpgan_model_path: str
    facexlib_model_rootpath: str
    upscale: float
    gpu_id: Optional[int]


class _SafeGFPGANer:
    """GFPGAN helper that NEVER downloads weights.

    Differences from gfpgan.utils.GFPGANer:
    - model_path must be a local file (no URL)
    - FaceRestoreHelper model_rootpath is configurable (typically mounted)
    """

    def __init__(
        self,
        model_path: str,
        facexlib_model_rootpath: str,
        upscale: float,
        bg_upsampler: Optional[RealESRGANer],
        device: Optional[str] = None,
    ):
        import torch
        from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

        if str(model_path).startswith("http://") or str(model_path).startswith("https://"):
            raise HTTPException(status_code=400, detail="GFPGAN model_path must be a local file path (no URL).")
        _require_file(
            model_path,
            hint={
                "error": "Missing GFPGAN model weights",
                "gfpgan_model_path": model_path,
                "download_url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
                "note": "Download GFPGAN weights to mounted storage and set gfpgan_model_path.",
            },
        )
        _require_facexlib_models(facexlib_model_rootpath)

        self.upscale = float(upscale)
        self.bg_upsampler = bg_upsampler

        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Init model (clean)
        self.gfpgan = GFPGANv1Clean(
            out_size=512,
            num_style_feat=512,
            channel_multiplier=2,
            decoder_load_path=None,
            fix_decoder=False,
            num_mlp=8,
            input_is_latent=True,
            different_w=True,
            narrow=1,
            sft_half=True,
        )
        loadnet = torch.load(model_path, map_location="cpu")
        keyname = "params_ema" if "params_ema" in loadnet else "params"
        self.gfpgan.load_state_dict(loadnet[keyname], strict=True)
        self.gfpgan.eval()
        self.gfpgan = self.gfpgan.to(self.device)

        # Face helper (IMPORTANT: model_rootpath points to mounted facexlib weights dir)
        self.face_helper = FaceRestoreHelper(
            self.upscale,
            face_size=512,
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=True,
            device=self.device,
            model_rootpath=facexlib_model_rootpath,
        )

    @staticmethod
    def _to_tensor(face_bgr: np.ndarray):
        face_t = img2tensor(face_bgr / 255.0, bgr2rgb=True, float32=True)
        normalize(face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        return face_t.unsqueeze(0)

    def enhance(self, img: np.ndarray, only_center_face: bool = False, paste_back: bool = True) -> np.ndarray:
        import torch

        self.face_helper.clean_all()
        self.face_helper.read_image(img)
        self.face_helper.get_face_landmarks_5(only_center_face=only_center_face, eye_dist_threshold=5)
        self.face_helper.align_warp_face()

        # Face restoration
        for cropped_face in self.face_helper.cropped_faces:
            face_t = self._to_tensor(cropped_face).to(self.device)
            try:
                with torch.no_grad():
                    output = self.gfpgan(face_t, return_rgb=False, weight=0.5)[0]
                restored_face = tensor2img(output.squeeze(0), rgb2bgr=True, min_max=(-1, 1))
            except RuntimeError:
                restored_face = cropped_face
            restored_face = restored_face.astype("uint8")
            self.face_helper.add_restored_face(restored_face)

        # Background upscale + paste back
        if paste_back:
            bg_img = None
            if self.bg_upsampler is not None:
                bg_img = self.bg_upsampler.enhance(img, outscale=self.upscale)[0]
            self.face_helper.get_inverse_affine(None)
            restored_img = self.face_helper.paste_faces_to_input_image(upsample_img=bg_img)
            return restored_img
        # aligned-only mode not used by this server
        return img


class UpscaleRequestJSON(BaseModel):
    image_base64: str = Field(..., description="Base64 image bytes (with or without data URI prefix)")
    model_name: Optional[str] = Field(None, description="Model name (omit to use server default)")
    model_path: Optional[str] = Field(
        None, description="Optional local path to model weights (.pth). If set, server will NOT download."
    )
    wdn_model_path: Optional[str] = Field(
        None,
        description="For realesr-general-x4v3: optional local path to wdn weights (.pth) when overriding model_path",
    )
    outscale: float = Field(4.0, ge=0.5, le=8.0)
    denoise_strength: float = Field(0.5, ge=0.0, le=1.0)
    tile: int = Field(0, ge=0, le=2048)
    tile_pad: int = Field(10, ge=0, le=64)
    pre_pad: int = Field(0, ge=0, le=64)
    fp32: bool = Field(False)
    gpu_id: Optional[int] = Field(None, description="GPU device id (None means auto)")
    face_enhance: bool = Field(False)


class UpscaleURLRequest(BaseModel):
    """URL-only request. Server downloads the image and uses server-side defaults for perf knobs."""

    model_config = ConfigDict(extra="forbid")
    image_url: str = Field(..., description="Input image URL (http/https). Server will download it.")
    outscale: float = Field(4.0, ge=0.5, le=8.0, description="Final upscale factor (user-controllable).")
    face_enhance: bool = Field(False)

class UpscaleInputRequest(BaseModel):
    """Flexible input: URL / local path / base64 / data URI."""
    model_config = ConfigDict(extra="forbid")
    image: str = Field(..., description="image_url, local path, base64 string, or data URI")
    outscale: float = Field(4.0, ge=0.5, le=8.0)
    face_enhance: bool = Field(False)
    output_image_path: Optional[str] = Field(
        None,
        description="If provided, server saves output image to this absolute path.",
    )
    return_image_base64: bool = Field(
        True,
        description="Whether to include base64 image in response (set false when output_image_path is used).",
    )

class UpscaleResponse(BaseModel):
    image_base64: Optional[str] = None
    output_image_path: Optional[str] = None
    time_cost: Optional[float] = None
    inference_start_time: Optional[float] = None
    inference_end_time: Optional[float] = None
    timing: Optional[Dict[str, float]] = None


def create_app(
    weights_dir: str,
    max_concurrency: int = 1,
    gfpgan_model_path: Optional[str] = None,
    facexlib_model_rootpath: Optional[str] = None,
    default_model_name: str = "RealESRGAN_x4plus",
    default_model_path: Optional[str] = None,
    default_wdn_model_path: Optional[str] = None,
    # Server-side defaults (client cannot override; like cache-dit's manager config)
    url_only: bool = True,
    tile: int = 0,
    tile_pad: int = 10,
    pre_pad: int = 0,
    fp32: bool = False,
    gpu_id: Optional[int] = None,
    denoise_strength: float = 0.5,
    download_timeout: float = 20.0,
    max_image_bytes: int = 20 * 1024 * 1024,
) -> FastAPI:
    sem = asyncio.Semaphore(int(max_concurrency))
    gfpgan_model_path = gfpgan_model_path or "/nas/zhoubian/models/GFPGAN/GFPGANv1.3.pth"
    facexlib_model_rootpath = facexlib_model_rootpath or _default_facexlib_rootpath()
    manager = RealESRGANManager(
        weights_dir=weights_dir,
        facexlib_model_rootpath=facexlib_model_rootpath,
        default_model_name=default_model_name,
        default_model_path=default_model_path,
        default_wdn_model_path=default_wdn_model_path,
    )

    server_gpu_id_int = gpu_id

    app = FastAPI(
        title="Real-ESRGAN Serving API",
        description="Image upscaling/restoration API for Real-ESRGAN (no auto-download weights).",
        version="1.0.0",
    )

    @app.get("/health")
    async def health():
        return Response(status_code=200, content="OK")

    @app.get("/get_model_info")
    async def get_model_info():
        return JSONResponse(content=manager.get_model_info())

    @app.post("/upscale")
    async def upscale(
        file: UploadFile = File(...),
        model_name: Optional[str] = Form(None),
        model_path: Optional[str] = Form(None),
        wdn_model_path: Optional[str] = Form(None),
        outscale: float = Form(4.0),
        denoise_strength: float = Form(0.5),
        tile: int = Form(0),
        tile_pad: int = Form(10),
        pre_pad: int = Form(0),
        fp32: bool = Form(False),
        gpu_id: Optional[int] = Form(None),
        face_enhance: bool = Form(False),
    ):
        if url_only:
            raise HTTPException(status_code=400, detail="This server is configured for URL-only mode. Use POST /upscale_url.")
        data = await file.read()
        img = _imdecode(data)
        async with sem:
            output = await asyncio.get_event_loop().run_in_executor(
                None,
                manager.enhance,
                img,
                model_name,
                model_path,
                wdn_model_path,
                outscale,
                denoise_strength,
                tile,
                tile_pad,
                pre_pad,
                fp32,
                gpu_id,
                face_enhance,
                gfpgan_model_path,
            )
        return Response(content=_encode_png(output), media_type="image/png")

    @app.post("/upscale_json")
    async def upscale_json(req: UpscaleRequestJSON):
        if url_only:
            raise HTTPException(status_code=400, detail="This server is configured for URL-only mode. Use POST /upscale_url.")
        s = req.image_base64.strip()
        if s.startswith("data:"):
            s = s.split(",", 1)[-1]
        try:
            data = base64.b64decode(s, validate=False)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64: {type(e).__name__}: {e}")
        img = _imdecode(data)
        async with sem:
            output = await asyncio.get_event_loop().run_in_executor(
                None,
                manager.enhance,
                img,
                req.model_name,
                req.model_path,
                req.wdn_model_path,
                req.outscale,
                req.denoise_strength,
                req.tile,
                req.tile_pad,
                req.pre_pad,
                req.fp32,
                req.gpu_id,
                req.face_enhance,
                gfpgan_model_path,
            )
        out_b64 = base64.b64encode(_encode_png(output)).decode("ascii")
        return JSONResponse(content={"image_base64": out_b64})

    @app.post("/upscale_url")
    async def upscale_url(req: UpscaleURLRequest):
        # URL-only endpoint: client can only pass image_url (+ outscale + face_enhance).
        t0 = time.perf_counter()
        t_download0 = time.perf_counter()
        img_bytes = _download_image_bytes(req.image_url, timeout_s=download_timeout, max_bytes=max_image_bytes)
        t_download1 = time.perf_counter()

        t_decode0 = time.perf_counter()
        img = _imdecode(img_bytes)
        t_decode1 = time.perf_counter()

        async with sem:
            t_infer0 = time.perf_counter()
            output = await asyncio.get_event_loop().run_in_executor(
                None,
                manager.enhance,
                img,
                None,
                None,
                None,
                req.outscale,
                denoise_strength,
                tile,
                tile_pad,
                pre_pad,
                fp32,
                server_gpu_id_int,
                req.face_enhance,
                gfpgan_model_path,
            )
            t_infer1 = time.perf_counter()

        t_encode0 = time.perf_counter()
        out_bytes = _encode_png(output)
        t_encode1 = time.perf_counter()

        t1 = time.perf_counter()
        timing = _Timing(
            download_ms=_ms(t_download1 - t_download0),
            decode_ms=_ms(t_decode1 - t_decode0),
            infer_ms=_ms(t_infer1 - t_infer0),
            encode_ms=_ms(t_encode1 - t_encode0),
            total_ms=_ms(t1 - t0),
        )

        logger.info(
            "upscale_url done total=%sms download=%sms decode=%sms infer=%sms encode=%sms face_enhance=%s outscale=%s url=%s",
            timing.total_ms,
            timing.download_ms,
            timing.decode_ms,
            timing.infer_ms,
            timing.encode_ms,
            req.face_enhance,
            req.outscale,
            req.image_url,
        )

        return Response(
            content=out_bytes,
            media_type="image/png",
            headers=_timing_headers(timing),
        )

    @app.post("/upscale_input", response_model=UpscaleResponse)
    async def upscale_input(req: UpscaleInputRequest):
        if url_only:
            raise HTTPException(status_code=400, detail="This server is configured for URL-only mode. Use POST /upscale_url.")

        t0 = time.perf_counter()
        t_load0 = time.perf_counter()
        img_bytes = _load_image_bytes_from_input(
            req.image,
            download_timeout_s=download_timeout,
            max_bytes=max_image_bytes,
        )
        t_load1 = time.perf_counter()

        t_decode0 = time.perf_counter()
        img = _imdecode(img_bytes)
        t_decode1 = time.perf_counter()

        inference_start_time = time.time()
        async with sem:
            t_infer0 = time.perf_counter()
            output = await asyncio.get_event_loop().run_in_executor(
                None,
                manager.enhance,
                img,
                None,
                None,
                None,
                req.outscale,
                denoise_strength,
                tile,
                tile_pad,
                pre_pad,
                fp32,
                server_gpu_id_int,
                req.face_enhance,
                gfpgan_model_path,
            )
            t_infer1 = time.perf_counter()
        inference_end_time = time.time()

        # Encode only when needed:
        # - return_image_base64=true -> encode to PNG for response payload
        # - output_image_path set    -> encode to requested extension and save to disk
        t_encode0 = time.perf_counter()
        out_bytes: Optional[bytes] = None
        if req.return_image_base64:
            out_bytes = _encode_png(output)
        t_encode1 = time.perf_counter()

        saved_path = None
        t_save0 = time.perf_counter()
        if req.output_image_path:
            saved_path = _validate_local_path(req.output_image_path, "output_image_path")
            os.makedirs(os.path.dirname(saved_path), exist_ok=True)
            # Re-encode based on requested extension
            out_bytes_for_file = _encode_image(output, saved_path)
            with open(saved_path, "wb") as f:
                f.write(out_bytes_for_file)
        t_save1 = time.perf_counter()

        t1 = time.perf_counter()
        timing = {
            "load_ms": _ms(t_load1 - t_load0),
            "decode_ms": _ms(t_decode1 - t_decode0),
            "infer_ms": _ms(t_infer1 - t_infer0),
            "encode_ms": _ms(t_encode1 - t_encode0),
            "save_ms": _ms(t_save1 - t_save0),
            "total_ms": _ms(t1 - t0),
        }

        img_b64 = None
        if req.return_image_base64:
            if out_bytes is None:
                raise HTTPException(status_code=500, detail="Internal: expected out_bytes for base64 response.")
            img_b64 = base64.b64encode(out_bytes).decode("ascii")

        logger.info(
            "upscale_input done total=%sms load=%sms decode=%sms infer=%sms encode=%sms save=%sms face_enhance=%s outscale=%s saved=%s return_b64=%s",
            timing["total_ms"],
            timing["load_ms"],
            timing["decode_ms"],
            timing["infer_ms"],
            timing["encode_ms"],
            timing["save_ms"],
            req.face_enhance,
            req.outscale,
            bool(saved_path),
            req.return_image_base64,
        )

        return UpscaleResponse(
            image_base64=img_b64,
            output_image_path=saved_path,
            time_cost=(inference_end_time - inference_start_time),
            inference_start_time=inference_start_time,
            inference_end_time=inference_end_time,
            timing=timing,
        )

    return app


# Default app for uvicorn module import.
app = create_app(
    weights_dir=os.environ.get("REALESRGAN_WEIGHTS_DIR", _default_weights_dir()),
    max_concurrency=int(os.environ.get("REALESRGAN_MAX_CONCURRENCY", "1")),
    gfpgan_model_path=os.environ.get("GFPGAN_MODEL_PATH"),
    facexlib_model_rootpath=os.environ.get("FACEXLIB_MODEL_ROOTPATH") or None,
    default_model_name=os.environ.get("REALESRGAN_DEFAULT_MODEL_NAME", "RealESRGAN_x4plus"),
    default_model_path=os.environ.get("REALESRGAN_DEFAULT_MODEL_PATH") or None,
    default_wdn_model_path=os.environ.get("REALESRGAN_DEFAULT_WDN_MODEL_PATH") or None,
    url_only=os.environ.get("REALESRGAN_URL_ONLY", "0") == "1",
    tile=int(os.environ.get("REALESRGAN_TILE", "0")),
    tile_pad=int(os.environ.get("REALESRGAN_TILE_PAD", "10")),
    pre_pad=int(os.environ.get("REALESRGAN_PRE_PAD", "0")),
    fp32=os.environ.get("REALESRGAN_FP32", "0") == "1",
    gpu_id=(int(os.environ["REALESRGAN_GPU_ID"]) if os.environ.get("REALESRGAN_GPU_ID") else None),
    denoise_strength=float(os.environ.get("REALESRGAN_DENOISE_STRENGTH", "0.5")),
    download_timeout=float(os.environ.get("REALESRGAN_DOWNLOAD_TIMEOUT", "20")),
    max_image_bytes=int(os.environ.get("REALESRGAN_MAX_IMAGE_BYTES", str(20 * 1024 * 1024))),
)

