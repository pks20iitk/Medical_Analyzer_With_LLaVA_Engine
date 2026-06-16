"""
image_preprocessor.py
──────────────────────
Production-grade image preprocessing pipeline for LLaVA inference.

Handles:
  - Loading from file path, URL, base64, numpy array, bytes
  - Format validation and conversion (DICOM, TIFF, WebP, etc.)
  - Quality checks (resolution, blur, brightness, contrast)
  - Resize strategies (pad, crop, letterbox, tile)
  - DICOM → PNG conversion (requires pydicom)
  - Augmentation for fine-tuning data pipelines
  - Batch preparation
  - EXIF-aware rotation correction
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union
from urllib.request import urlopen, Request
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageEnhance, ExifTags

logger = logging.getLogger(__name__)

# Optional heavy dependencies
try:
    import pydicom
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False
    logger.debug("pydicom not installed — DICOM support disabled.")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    logger.debug("opencv-python not installed — blur detection disabled.")


# ──────────────────────────────────────────────────────────────────────────────
# Enums & Config
# ──────────────────────────────────────────────────────────────────────────────

class ResizeMode(str, Enum):
    PAD          = "pad"        # Pad to square with black bars
    CROP         = "crop"       # Centre-crop to square
    LETTERBOX    = "letterbox"  # Preserve aspect, pad both sides
    STRETCH      = "stretch"    # Ignore aspect, stretch to target
    THUMBNAIL    = "thumbnail"  # Shrink only (never enlarge)


class ImageQuality(str, Enum):
    GOOD      = "good"
    ACCEPTABLE = "acceptable"
    POOR      = "poor"
    REJECTED  = "rejected"


@dataclass
class PreprocessConfig:
    """Configuration for the image preprocessing pipeline."""
    target_size: tuple[int, int] = (336, 336)   # LLaVA-NeXT default
    resize_mode: ResizeMode = ResizeMode.LETTERBOX
    output_format: str = "RGB"                  # "RGB" | "L" | "RGBA"

    # Quality thresholds
    min_resolution: tuple[int, int] = (64, 64)
    max_resolution: tuple[int, int] = (4096, 4096)
    min_brightness: float = 0.05               # 0–1 mean pixel intensity
    max_brightness: float = 0.98
    min_contrast: float = 0.02                 # std dev of pixel intensities
    blur_threshold: float = 100.0              # Laplacian variance threshold

    # Normalisation (applied only if normalize=True)
    normalize: bool = False                    # Usually False — processor handles this
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std:  tuple[float, ...] = (0.229, 0.224, 0.225)

    # Augmentation (for fine-tuning pipelines)
    augment: bool = False
    aug_brightness_factor: float = 0.2
    aug_contrast_factor: float = 0.2
    aug_horizontal_flip_prob: float = 0.5

    # DICOM
    dicom_window_center: Optional[float] = None
    dicom_window_width: Optional[float] = None

    # HTTP
    http_timeout: int = 10
    http_user_agent: str = "LLaVA-Pipeline/1.0"


@dataclass
class PreprocessResult:
    """Output from the preprocessor."""
    image: Image.Image
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    quality: ImageQuality
    quality_notes: list[str] = field(default_factory=list)
    source_type: str = "unknown"       # "file" | "url" | "base64" | "numpy" | "bytes" | "dicom"
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.quality not in (ImageQuality.REJECTED,) and self.error is None


# ──────────────────────────────────────────────────────────────────────────────
# Core Preprocessor
# ──────────────────────────────────────────────────────────────────────────────

class ImagePreprocessor:
    """
    Universal image preprocessor for LLaVA inference pipelines.

    Supports multiple input formats, quality checking, resizing strategies,
    DICOM conversion, and optional augmentation.
    """

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()

    # ── Loading ────────────────────────────────────────────────────────────────

    def load(
        self,
        source: Union[str, Path, bytes, np.ndarray, Image.Image],
    ) -> PreprocessResult:
        """
        Universal loader — detects source type and loads accordingly.

        Accepts:
          - str/Path: local file path OR http/https URL OR base64 data URI
          - bytes: raw image bytes
          - numpy.ndarray: HWC uint8 array (BGR or RGB)
          - PIL.Image.Image: passed through
        """
        try:
            if isinstance(source, Image.Image):
                return self._from_pil(source)
            elif isinstance(source, np.ndarray):
                return self._from_numpy(source)
            elif isinstance(source, bytes):
                return self._from_bytes(source)
            elif isinstance(source, (str, Path)):
                s = str(source)
                if s.startswith("data:image"):
                    return self._from_base64(s)
                elif s.startswith("http://") or s.startswith("https://"):
                    return self._from_url(s)
                elif s.endswith(".dcm") or s.endswith(".dicom"):
                    return self._from_dicom(Path(s))
                else:
                    return self._from_file(Path(s))
            else:
                raise TypeError(f"Unsupported source type: {type(source)}")
        except Exception as exc:
            logger.error("Load failed: %s", exc)
            return PreprocessResult(
                image=Image.new("RGB", self.config.target_size, (128, 128, 128)),
                original_size=(0, 0),
                processed_size=self.config.target_size,
                quality=ImageQuality.REJECTED,
                quality_notes=[str(exc)],
                error=str(exc),
            )

    def _from_pil(self, img: Image.Image) -> PreprocessResult:
        orig_size = img.size
        img = self._correct_exif_rotation(img)
        return PreprocessResult(
            image=img.convert(self.config.output_format),
            original_size=orig_size,
            processed_size=img.size,
            quality=ImageQuality.GOOD,
            source_type="pil",
        )

    def _from_numpy(self, arr: np.ndarray) -> PreprocessResult:
        if arr.ndim == 2:
            img = Image.fromarray(arr, mode="L")
        elif arr.shape[2] == 4:
            img = Image.fromarray(arr, mode="RGBA")
        else:
            img = Image.fromarray(arr, mode="RGB")
        orig_size = img.size
        return PreprocessResult(
            image=img.convert(self.config.output_format),
            original_size=orig_size,
            processed_size=img.size,
            quality=ImageQuality.GOOD,
            source_type="numpy",
        )

    def _from_bytes(self, data: bytes) -> PreprocessResult:
        img = Image.open(io.BytesIO(data))
        orig_size = img.size
        return PreprocessResult(
            image=img.convert(self.config.output_format),
            original_size=orig_size,
            processed_size=img.size,
            quality=ImageQuality.GOOD,
            source_type="bytes",
        )

    def _from_base64(self, data_uri: str) -> PreprocessResult:
        # data:image/jpeg;base64,<data>
        match = re.match(r"data:image/[^;]+;base64,(.+)", data_uri, re.DOTALL)
        if not match:
            raise ValueError("Invalid base64 data URI format.")
        raw = base64.b64decode(match.group(1))
        result = self._from_bytes(raw)
        result.source_type = "base64"
        return result

    def _from_url(self, url: str) -> PreprocessResult:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Only http/https URLs supported, got: {parsed.scheme}")
        req = Request(url, headers={"User-Agent": self.config.http_user_agent})
        with urlopen(req, timeout=self.config.http_timeout) as response:
            data = response.read()
        result = self._from_bytes(data)
        result.source_type = "url"
        return result

    def _from_file(self, path: Path) -> PreprocessResult:
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        img = Image.open(path)
        orig_size = img.size
        img = self._correct_exif_rotation(img)
        return PreprocessResult(
            image=img.convert(self.config.output_format),
            original_size=orig_size,
            processed_size=img.size,
            quality=ImageQuality.GOOD,
            source_type="file",
        )

    def _from_dicom(self, path: Path) -> PreprocessResult:
        if not DICOM_AVAILABLE:
            raise ImportError("pydicom is required for DICOM support: pip install pydicom")
        ds = pydicom.dcmread(str(path))
        pixel_array = ds.pixel_array.astype(np.float32)

        # Apply window/level if specified or use DICOM tags
        wc = self.config.dicom_window_center or float(getattr(ds, "WindowCenter", pixel_array.mean()))
        ww = self.config.dicom_window_width  or float(getattr(ds, "WindowWidth",  pixel_array.std() * 4))

        lo = wc - ww / 2
        hi = wc + ww / 2
        pixel_array = np.clip(pixel_array, lo, hi)
        pixel_array = ((pixel_array - lo) / (hi - lo) * 255).astype(np.uint8)

        # Handle MONOCHROME1 (inverted)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixel_array = 255 - pixel_array

        img = Image.fromarray(pixel_array).convert("RGB")
        return PreprocessResult(
            image=img,
            original_size=img.size,
            processed_size=img.size,
            quality=ImageQuality.GOOD,
            source_type="dicom",
        )

    # ── EXIF Rotation ──────────────────────────────────────────────────────────

    @staticmethod
    def _correct_exif_rotation(img: Image.Image) -> Image.Image:
        try:
            exif = img._getexif()
            if exif is None:
                return img
            orientation_key = next(
                (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), None
            )
            if orientation_key is None:
                return img
            orientation = exif.get(orientation_key)
            rotations = {3: 180, 6: 270, 8: 90}
            if orientation in rotations:
                return img.rotate(rotations[orientation], expand=True)
        except Exception:
            pass
        return img

    # ── Quality Checks ─────────────────────────────────────────────────────────

    def check_quality(self, img: Image.Image) -> tuple[ImageQuality, list[str]]:
        """
        Assess image quality and return (quality_enum, list_of_notes).
        Checks: resolution, brightness, contrast, blur.
        """
        notes: list[str] = []
        quality = ImageQuality.GOOD
        w, h = img.size

        # Resolution check
        min_w, min_h = self.config.min_resolution
        max_w, max_h = self.config.max_resolution
        if w < min_w or h < min_h:
            notes.append(f"Resolution too low: {w}×{h} (min {min_w}×{min_h})")
            quality = ImageQuality.REJECTED
        elif w > max_w or h > max_h:
            notes.append(f"Resolution very large: {w}×{h} — will be downscaled")
            quality = ImageQuality.ACCEPTABLE

        # Brightness check
        arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
        brightness = float(arr.mean())
        if brightness < self.config.min_brightness:
            notes.append(f"Image too dark: brightness={brightness:.3f}")
            quality = min(quality, ImageQuality.POOR)
        elif brightness > self.config.max_brightness:
            notes.append(f"Image too bright / overexposed: brightness={brightness:.3f}")
            quality = min(quality, ImageQuality.POOR)

        # Contrast check
        contrast = float(arr.std())
        if contrast < self.config.min_contrast:
            notes.append(f"Very low contrast: std={contrast:.4f}")
            quality = min(quality, ImageQuality.POOR)

        # Blur check (requires OpenCV or fallback to Laplacian via PIL)
        if CV2_AVAILABLE:
            gray = np.array(img.convert("L"))
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if lap_var < self.config.blur_threshold:
                notes.append(f"Image appears blurry: Laplacian variance={lap_var:.1f}")
                quality = min(quality, ImageQuality.POOR)
        else:
            # PIL fallback blur detection
            gray_pil = img.convert("L")
            filtered = gray_pil.filter(ImageFilter.FIND_EDGES)
            edge_arr = np.array(filtered, dtype=np.float32)
            edge_energy = float(edge_arr.var())
            if edge_energy < 50.0:
                notes.append(f"Image may be blurry: edge energy={edge_energy:.1f}")
                quality = min(quality, ImageQuality.ACCEPTABLE)

        return quality, notes

    # ── Resize Strategies ──────────────────────────────────────────────────────

    def resize(self, img: Image.Image) -> Image.Image:
        """Apply the configured resize strategy."""
        target_w, target_h = self.config.target_size
        mode = self.config.resize_mode

        if mode == ResizeMode.STRETCH:
            return img.resize((target_w, target_h), Image.LANCZOS)

        elif mode == ResizeMode.THUMBNAIL:
            out = img.copy()
            out.thumbnail((target_w, target_h), Image.LANCZOS)
            return out

        elif mode == ResizeMode.CROP:
            # Centre-crop to target aspect ratio first
            src_w, src_h = img.size
            target_ratio = target_w / target_h
            src_ratio = src_w / src_h
            if src_ratio > target_ratio:
                new_w = int(src_h * target_ratio)
                left = (src_w - new_w) // 2
                img = img.crop((left, 0, left + new_w, src_h))
            else:
                new_h = int(src_w / target_ratio)
                top = (src_h - new_h) // 2
                img = img.crop((0, top, src_w, top + new_h))
            return img.resize((target_w, target_h), Image.LANCZOS)

        elif mode in (ResizeMode.PAD, ResizeMode.LETTERBOX):
            # Scale to fit inside target, then pad
            img.thumbnail((target_w, target_h), Image.LANCZOS)
            padded = Image.new(self.config.output_format, (target_w, target_h), (0, 0, 0))
            offset_x = (target_w - img.width) // 2
            offset_y = (target_h - img.height) // 2
            padded.paste(img, (offset_x, offset_y))
            return padded

        return img

    # ── Augmentation ───────────────────────────────────────────────────────────

    def augment(self, img: Image.Image) -> Image.Image:
        """Apply stochastic augmentation (for fine-tuning data pipelines)."""
        import random

        # Brightness jitter
        factor = 1.0 + random.uniform(
            -self.config.aug_brightness_factor,
             self.config.aug_brightness_factor
        )
        img = ImageEnhance.Brightness(img).enhance(factor)

        # Contrast jitter
        factor = 1.0 + random.uniform(
            -self.config.aug_contrast_factor,
             self.config.aug_contrast_factor
        )
        img = ImageEnhance.Contrast(img).enhance(factor)

        # Horizontal flip
        if random.random() < self.config.aug_horizontal_flip_prob:
            img = ImageOps.mirror(img)

        return img

    # ── Full Pipeline ──────────────────────────────────────────────────────────

    def process(
        self,
        source: Union[str, Path, bytes, np.ndarray, Image.Image],
        check_quality: bool = True,
        resize: bool = True,
        augment: bool = False,
    ) -> PreprocessResult:
        """
        Full preprocessing pipeline:
          load → quality check → resize → (optional augment)

        Returns PreprocessResult with processed PIL Image and metadata.
        """
        result = self.load(source)
        if not result.ok:
            return result

        # Quality check
        if check_quality:
            quality, notes = self.check_quality(result.image)
            result.quality = quality
            result.quality_notes = notes
            if quality == ImageQuality.REJECTED:
                result.error = "Image rejected by quality check: " + "; ".join(notes)
                return result

        # Resize
        if resize:
            result.image = self.resize(result.image)
            result.processed_size = result.image.size

        # Augment
        if augment or self.config.augment:
            result.image = self.augment(result.image)

        # Convert to final mode
        result.image = result.image.convert(self.config.output_format)

        return result

    # ── Batch Processing ───────────────────────────────────────────────────────

    def process_batch(
        self,
        sources: list,
        check_quality: bool = True,
        resize: bool = True,
        skip_rejected: bool = False,
    ) -> list[PreprocessResult]:
        """
        Process a list of image sources.

        Args:
            sources: List of paths, URLs, PIL images, etc.
            check_quality: Run quality checks.
            resize: Apply resize.
            skip_rejected: If True, filter out rejected images silently.

        Returns:
            List of PreprocessResult (same length as input unless skip_rejected=True).
        """
        results = []
        for src in sources:
            r = self.process(src, check_quality=check_quality, resize=resize)
            if skip_rejected and not r.ok:
                logger.warning("Skipped rejected image: %s", r.quality_notes)
                continue
            results.append(r)
        return results

    # ── Utilities ──────────────────────────────────────────────────────────────

    @staticmethod
    def to_base64(img: Image.Image, fmt: str = "JPEG", quality: int = 85) -> str:
        """Convert PIL Image to base64 data URI."""
        buf = io.BytesIO()
        img.save(buf, format=fmt, quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        mime = "jpeg" if fmt.upper() == "JPEG" else fmt.lower()
        return f"data:image/{mime};base64,{b64}"

    @staticmethod
    def to_bytes(img: Image.Image, fmt: str = "JPEG", quality: int = 85) -> bytes:
        """Convert PIL Image to raw bytes."""
        buf = io.BytesIO()
        img.save(buf, format=fmt, quality=quality)
        return buf.getvalue()

    @staticmethod
    def tile_image(
        img: Image.Image,
        tile_size: int = 336,
        overlap: int = 0,
    ) -> list[tuple[Image.Image, tuple[int, int, int, int]]]:
        """
        Tile a large image into overlapping patches.
        Returns list of (tile, (x1, y1, x2, y2)) tuples.
        Useful for very high-res images beyond LLaVA-NeXT AnyRes limit.
        """
        w, h = img.size
        stride = tile_size - overlap
        tiles: list[tuple[Image.Image, tuple[int, int, int, int]]] = []
        y = 0
        while y < h:
            x = 0
            while x < w:
                x2 = min(x + tile_size, w)
                y2 = min(y + tile_size, h)
                tile = img.crop((x, y, x2, y2))
                # Pad if smaller than tile_size
                if tile.size != (tile_size, tile_size):
                    padded = Image.new("RGB", (tile_size, tile_size), 0)
                    padded.paste(tile, (0, 0))
                    tile = padded
                tiles.append((tile, (x, y, x2, y2)))
                x += stride
            y += stride
        return tiles
