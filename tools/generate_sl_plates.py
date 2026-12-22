#!/usr/bin/env python3
"""
Commercial-Safe Synthetic Sri Lankan Number Plate Generator (for PaddleOCR).

Generates a 100% synthetic, reproducible dataset of Sri Lankan vehicle license
plate crops formatted directly for PaddleOCR recognition fine-tuning
(e.g., PP-OCRv6_tiny / PP-OCRv5_mobile_rec, Apache 2.0).

No external or research-only datasets are downloaded or referenced.

Usage:
    python tools/generate_sl_plates.py --num-samples 10000 --out-dir ./datasets/sl_plates_synth --save-preview
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import string
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Official 9 Sri Lankan province codes
PROVINCES: Tuple[str, ...] = ("WP", "CP", "SP", "NW", "NC", "UP", "SG", "EP", "NP")

# Common realistic Sri Lankan modern 3-letter series prefixes (blended with full A-Z for OCR coverage)
COMMON_3LETTER_PREFIXES: Tuple[str, ...] = (
    "CAA", "CAB", "CAC", "CAD", "CAE", "CAF", "CAG", "CAH", "CAJ", "CAK",
    "CAL", "CAM", "CAN", "CAP", "CAQ", "CAR", "CAS", "CAT", "CAU", "CAV",
    "CAW", "CAX", "CAY", "CAZ", "CBA", "CBB", "CBC", "CBD", "CBE", "CBF",
    "CBG", "CBH", "CBI", "CBJ", "CBK", "CBL", "CBM", "CBN", "BGA", "BGB",
    "BGC", "BGD", "BGE", "BHA", "BHB", "BHC", "BAA", "BAB", "BBA", "BBB",
    "GAA", "HAA", "KAA", "PAA", "QAA", "RAA", "SAA", "TAA", "VAA", "WAA",
)

COMMON_2LETTER_PREFIXES: Tuple[str, ...] = (
    "KA", "KB", "KC", "KD", "KE", "KF", "KG", "KH", "KI", "KJ", "KK", "KL",
    "GA", "GB", "GC", "GD", "GE", "GF", "GG", "GH", "HA", "HB", "HC", "HD",
    "PA", "PB", "PC", "PD", "PE", "PF", "QA", "QB", "RA", "RB", "SA", "SB",
    "TA", "TB", "VA", "VB", "WA", "WB", "XA", "YA", "ZA",
)

# Candidate system bold/condensed sans-serif fonts (macOS & Linux)
SYSTEM_FONT_CANDIDATES: Tuple[str, ...] = (
    # Condensed / narrow bold fonts (closest to Sri Lankan DMT FE-Schrift / condensed plates)
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSansNarrow-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    # Standard bold sans-serif fallbacks
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
)

# Aspect ratio threshold matching anpr/sl_plate_postprocess.py two-line strip splitting
SPLIT_STRIP_ASPECT_THRESHOLD: float = 2.2


@dataclass(frozen=True)
class PlateSpec:
    """Describes a single synthetic Sri Lankan number plate instance."""

    plate_format: str  # "modern_3letter" | "modern_2letter" | "older_numeric"
    prefix: str        # e.g., "CAA", "KA", "250"
    digits: str        # e.g., "1234"
    province: Optional[str]  # e.g., "WP" or None
    two_line: bool
    is_yellow: bool
    is_ir: bool
    has_emblem: bool

    def format_label(
        self,
        *,
        strip_hyphens: bool = False,
        include_province: bool = False,
    ) -> str:
        sep = "" if strip_hyphens else "-"
        core = f"{self.prefix}{sep}{self.digits}"
        if include_province and self.province:
            return f"{self.province} {core}"
        return core

    def format_top_strip_label(self, *, include_province: bool = False) -> str:
        if include_province and self.province:
            return f"{self.province} {self.prefix}"
        return self.prefix

    def format_bottom_strip_label(self) -> str:
        return self.digits


class FontProvider:
    """Loads and caches TrueType fonts with automatic system fallback."""

    def __init__(self, font_path: Optional[str] = None) -> None:
        self.font_path: Optional[str] = self._resolve_font(font_path)
        self._cache: Dict[int, ImageFont.ImageFont] = {}

    @staticmethod
    def _resolve_font(font_path: Optional[str]) -> Optional[str]:
        if font_path:
            p = Path(font_path).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Specified --font-path does not exist: {p}")
            return str(p)

        for cand in SYSTEM_FONT_CANDIDATES:
            if os.path.isfile(cand):
                warnings.warn(
                    f"--font-path not provided; auto-discovered system font '{cand}'. "
                    "For best Sri Lankan plate fidelity, pass an OFL condensed bold TTF "
                    "(e.g., Barlow Condensed Bold or Oswald Bold) via --font-path.",
                    UserWarning,
                    stacklevel=2,
                )
                return cand

        warnings.warn(
            "--font-path not provided and no standard system bold sans-serif TTF was found; "
            "falling back to Pillow's built-in bitmap font.",
            UserWarning,
            stacklevel=2,
        )
        return None

    def get(self, size: int) -> ImageFont.ImageFont:
        size = max(8, int(size))
        if size not in self._cache:
            if self.font_path is not None:
                try:
                    self._cache[size] = ImageFont.truetype(self.font_path, size=size)
                except OSError:
                    self._cache[size] = ImageFont.load_default()
            else:
                self._cache[size] = ImageFont.load_default()
        return self._cache[size]


def sample_plate_spec(
    rng: random.Random,
    *,
    ir_ratio: float,
    two_line_ratio: float,
    yellow_ratio: float,
    province_ratio: float = 0.70,
) -> PlateSpec:
    """Samples a balanced Sri Lankan plate specification."""
    r_fmt = rng.random()
    if r_fmt < 0.50:
        plate_format = "modern_3letter"
        if rng.random() < 0.65:
            prefix = rng.choice(COMMON_3LETTER_PREFIXES)
        else:
            prefix = "".join(rng.choices(string.ascii_uppercase, k=3))
    elif r_fmt < 0.75:
        plate_format = "modern_2letter"
        if rng.random() < 0.65:
            prefix = rng.choice(COMMON_2LETTER_PREFIXES)
        else:
            prefix = "".join(rng.choices(string.ascii_uppercase, k=2))
    else:
        plate_format = "older_numeric"
        if rng.random() < 0.60:
            prefix = str(rng.randint(100, 399))
        else:
            prefix = str(rng.randint(10, 99))

    digits = f"{rng.randint(0, 9999):04d}"
    # Older numeric plates rarely carry modern province prefixes; modern plates use province_ratio
    eff_prov_ratio = province_ratio * 0.35 if plate_format == "older_numeric" else province_ratio
    province = rng.choice(PROVINCES) if rng.random() < eff_prov_ratio else None

    two_line = rng.random() < two_line_ratio
    is_yellow = rng.random() < yellow_ratio
    is_ir = rng.random() < ir_ratio
    has_emblem = (province is not None) and (rng.random() < 0.55)

    return PlateSpec(
        plate_format=plate_format,
        prefix=prefix,
        digits=digits,
        province=province,
        two_line=two_line,
        is_yellow=is_yellow,
        is_ir=is_ir,
        has_emblem=has_emblem,
    )


def _draw_emblem_band(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    rng: random.Random,
) -> None:
    """Draws a synthetic non-character placeholder emblem band (so OCR learns to ignore it)."""
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    # Stylized maroon/gold Sri Lankan placeholder shield/band (100% synthetic geometry)
    maroon = (rng.randint(115, 145), rng.randint(20, 40), rng.randint(35, 55))
    gold = (rng.randint(200, 235), rng.randint(160, 195), rng.randint(25, 55))
    draw.rectangle([x1, y1, x2, y2], fill=maroon, outline=(40, 40, 40), width=1)
    pad = max(2, min(w, h) // 6)
    draw.rectangle([x1 + pad, y1 + pad, x2 - pad, y2 - pad], outline=gold, width=1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    r = max(2, min(w, h) // 5)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=gold)


def _draw_embossed_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
    emboss: bool,
) -> None:
    x, y = pos
    if emboss:
        draw.text((x + 1, y + 1), text, font=font, fill=(140, 140, 140))
    draw.text((x, y), text, font=font, fill=fill)


def _fit_font_to_box(
    fonts: FontProvider,
    text: str,
    max_w: int,
    max_h: int,
    start_size: int,
) -> Tuple[ImageFont.ImageFont, int, int, int, int]:
    """Finds the largest font size <= start_size that fits within (max_w, max_h)."""
    dummy = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    size = max(10, start_size)
    while size >= 10:
        font = fonts.get(size)
        bbox = dummy.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= max_w and th <= max_h:
            return font, tw, th, bbox[0], bbox[1]
        size = max(10, int(size * 0.90) - 1)
    font = fonts.get(10)
    bbox = dummy.textbbox((0, 0), text, font=font)
    return font, bbox[2] - bbox[0], bbox[3] - bbox[1], bbox[0], bbox[1]


def render_clean_plate(
    spec: PlateSpec,
    fonts: FontProvider,
    rng: random.Random,
) -> np.ndarray:
    """Renders a clean synthetic Sri Lankan plate image in BGR uint8 format."""
    if spec.two_line:
        # Square-ish ~1.5:1 to 2.0:1 aspect ratio
        h = rng.randint(128, 152)
        aspect = rng.uniform(1.50, 1.95)
        w = int(round(h * aspect))
    else:
        # Wide ~4.0:1 to 5.0:1 aspect ratio
        h = rng.randint(84, 108)
        aspect = rng.uniform(4.0, 5.0)
        w = int(round(h * aspect))

    # Background color: white (private) vs yellow (commercial)
    if spec.is_yellow:
        bg_rgb = (rng.randint(235, 255), rng.randint(190, 224), rng.randint(12, 52))
    else:
        v = rng.randint(228, 248)
        bg_rgb = (v, v + rng.randint(-4, 4), v + rng.randint(-6, 4))
        bg_rgb = tuple(max(0, min(255, c)) for c in bg_rgb)

    ink = rng.randint(10, 34)
    text_rgb = (ink, ink, ink)
    emboss = rng.random() < 0.65

    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)

    # Subtle outer border frame
    if rng.random() < 0.85:
        border_w = rng.randint(2, 4)
        border_pad = rng.randint(2, 5)
        border_col = (rng.randint(15, 55),) * 3
        draw.rectangle(
            [border_pad, border_pad, w - 1 - border_pad, h - 1 - border_pad],
            outline=border_col,
            width=border_w,
        )

    # Mounting bolt / rivet dots
    if rng.random() < 0.70:
        bolt_r = rng.randint(2, 4)
        bolt_col = (rng.randint(60, 125),) * 3
        bx_off = int(w * rng.uniform(0.06, 0.14))
        by_top = int(h * rng.uniform(0.14, 0.24))
        if spec.two_line:
            bolt_positions = [(bx_off, by_top), (w - bx_off, by_top)]
            if rng.random() < 0.5:
                by_bot = h - by_top
                bolt_positions.extend([(bx_off, by_bot), (w - bx_off, by_bot)])
        else:
            bolt_positions = [(bx_off, h // 2), (w - bx_off, h // 2)]
        for bx, by in bolt_positions:
            draw.ellipse([bx - bolt_r, by - bolt_r, bx + bolt_r, by + bolt_r], fill=bolt_col)

    margin_x = int(w * 0.045)
    margin_y = int(h * 0.09)

    if not spec.two_line:
        # ── Single-Line Wide Plate ──────────────────────────────────────────
        left_x = margin_x
        if spec.province:
            prov_band_w = int(w * rng.uniform(0.11, 0.15))
            if spec.has_emblem:
                # Top small emblem + bottom province code stacked on left
                emb_h = int((h - 2 * margin_y) * 0.36)
                _draw_emblem_band(
                    draw,
                    left_x + 2,
                    margin_y + 2,
                    left_x + prov_band_w - 4,
                    margin_y + emb_h,
                    rng,
                )
                p_font, ptw, pth, px0, py0 = _fit_font_to_box(
                    fonts, spec.province, prov_band_w - 4, int((h - 2 * margin_y) * 0.48), int(h * 0.38)
                )
                px = left_x + (prov_band_w - ptw) // 2 - px0
                py = margin_y + emb_h + max(2, (h - 2 * margin_y - emb_h - pth) // 2) - py0
                _draw_embossed_text(draw, (px, py), spec.province, p_font, text_rgb, emboss)
            else:
                # Vertical-left stacked province letters (e.g., W over P) or compact horizontal
                if rng.random() < 0.55:
                    # Stacked vertical province letters
                    ch_h = (h - 2 * margin_y) // 2 - 2
                    p_font, _, _, _, _ = _fit_font_to_box(
                        fonts, spec.province[0], prov_band_w - 4, ch_h, int(h * 0.38)
                    )
                    for idx, ch in enumerate(spec.province):
                        bb = draw.textbbox((0, 0), ch, font=p_font)
                        cw, ch_px = bb[2] - bb[0], bb[3] - bb[1]
                        cx = left_x + (prov_band_w - cw) // 2 - bb[0]
                        cy = margin_y + idx * (ch_h + 2) + (ch_h - ch_px) // 2 - bb[1]
                        _draw_embossed_text(draw, (cx, cy), ch, p_font, text_rgb, emboss)
                else:
                    p_font, ptw, pth, px0, py0 = _fit_font_to_box(
                        fonts, spec.province, prov_band_w - 4, int(h * 0.42), int(h * 0.36)
                    )
                    px = left_x + (prov_band_w - ptw) // 2 - px0
                    py = (h - pth) // 2 - py0
                    _draw_embossed_text(draw, (px, py), spec.province, p_font, text_rgb, emboss)
            left_x += prov_band_w + int(w * 0.015)

        sep = "-" if rng.random() < 0.70 else " "
        main_text = f"{spec.prefix}{sep}{spec.digits}"
        avail_w = max(20, w - left_x - margin_x)
        avail_h = max(16, h - 2 * margin_y)
        m_font, mtw, mth, mx0, my0 = _fit_font_to_box(fonts, main_text, avail_w, avail_h, int(h * 0.80))
        mx = left_x + (avail_w - mtw) // 2 - mx0
        my = margin_y + (avail_h - mth) // 2 - my0
        _draw_embossed_text(draw, (mx, my), main_text, m_font, text_rgb, emboss)
    else:
        # ── Two-Line Square Plate ───────────────────────────────────────────
        mid_y = int(h * rng.uniform(0.47, 0.51))
        top_h = max(16, mid_y - margin_y)
        bot_h = max(16, h - margin_y - mid_y)
        top_left_x = margin_x

        if spec.province:
            prov_w = int(w * rng.uniform(0.20, 0.26))
            if spec.has_emblem:
                emb_w = max(8, int(prov_w * 0.36))
                _draw_emblem_band(
                    draw,
                    top_left_x,
                    margin_y + 2,
                    top_left_x + emb_w,
                    mid_y - 4,
                    rng,
                )
                top_left_x += emb_w + 4
                prov_w = max(18, prov_w - emb_w)
            p_font, ptw, pth, px0, py0 = _fit_font_to_box(
                fonts, spec.province, prov_w, int(top_h * 0.78), int(top_h * 0.72)
            )
            px = top_left_x + (prov_w - ptw) // 2 - px0
            py = margin_y + (top_h - pth) // 2 - py0
            _draw_embossed_text(draw, (px, py), spec.province, p_font, text_rgb, emboss)
            top_left_x += prov_w + int(w * 0.03)

        # Top line: prefix (e.g. CAA, KA, 250)
        avail_top_w = max(20, w - top_left_x - margin_x)
        t_font, ttw, tth, tx0, ty0 = _fit_font_to_box(
            fonts, spec.prefix, avail_top_w, int(top_h * 0.92), int(top_h * 0.95)
        )
        tx = top_left_x + (avail_top_w - ttw) // 2 - tx0
        ty = margin_y + (top_h - tth) // 2 - ty0
        _draw_embossed_text(draw, (tx, ty), spec.prefix, t_font, text_rgb, emboss)

        # Bottom line: 4 digits (e.g. 1234)
        avail_bot_w = max(20, w - 2 * margin_x)
        b_font, btw, bth, bx0, by0 = _fit_font_to_box(
            fonts, spec.digits, avail_bot_w, int(bot_h * 0.92), int(bot_h * 0.98)
        )
        bx = margin_x + (avail_bot_w - btw) // 2 - bx0
        by = mid_y + (bot_h - bth) // 2 - by0
        _draw_embossed_text(draw, (bx, by), spec.digits, b_font, text_rgb, emboss)

    # Convert RGB (Pillow) -> BGR (OpenCV)
    return cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def _apply_perspective_and_rotation(
    img: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Applies mild 3D homography (yaw/pitch/roll) and rotation (-8 to +8 deg)."""
    h, w = img.shape[:2]

    # Mild rotation (-8 to +8 degrees)
    angle = rng.uniform(-8.0, 8.0)
    M_rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    border_val = tuple(int(c) for c in np.median(img.reshape(-1, 3), axis=0))
    out = cv2.warpAffine(img, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)

    # Mild perspective warp (yaw/pitch jitter up to ~5% of width / ~7% of height)
    dx = w * 0.045
    dy = h * 0.065
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    jitter = np.column_stack([
        np_rng.uniform(-dx, dx, size=4),
        np_rng.uniform(-dy, dy, size=4),
    ]).astype(np.float32)
    dst = src + jitter
    # Clamp slightly inward so characters are never clipped outside frame
    dst[:, 0] = np.clip(dst[:, 0], 0, w - 1)
    dst[:, 1] = np.clip(dst[:, 1], 0, h - 1)
    H = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(out, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)
    return out


def _apply_motion_and_defocus_blur(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Applies directional motion blur and/or Gaussian defocus blur."""
    out = img
    if rng.random() < 0.45:
        ksize = rng.choice((3, 5, 7))
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        angle_rad = math.radians(rng.uniform(-35.0, 35.0))
        cx, cy = ksize // 2, ksize // 2
        for i in range(ksize):
            offset = i - cx
            x = int(round(cx + offset * math.cos(angle_rad)))
            y = int(round(cy + offset * math.sin(angle_rad)))
            if 0 <= x < ksize and 0 <= y < ksize:
                kernel[y, x] = 1.0
        s = float(kernel.sum())
        if s > 0:
            kernel /= s
            out = cv2.filter2D(out, -1, kernel)

    if rng.random() < 0.45:
        sigma = rng.uniform(0.4, 1.35)
        k = rng.choice((3, 5))
        out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma)
    return out


def _apply_lighting_and_weathering(
    img: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Applies uneven illumination gradients, diagonal shadows, vignette/dirt, and contrast jitter."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    # Subtle dirt / vignette darkening toward edges
    if rng.random() < 0.65:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx / max(1.0, w - 1.0)) * 2.0 - 1.0
        ny = (yy / max(1.0, h - 1.0)) * 2.0 - 1.0
        vig = 1.0 - rng.uniform(0.08, 0.25) * np.clip(nx * nx + ny * ny, 0.0, 1.5)
        out *= vig[:, :, None]

    # Uneven directional illumination gradient
    if rng.random() < 0.65:
        g_start = rng.uniform(0.70, 1.05)
        g_end = rng.uniform(0.75, 1.15)
        if rng.random() < 0.5:
            grad = np.linspace(g_start, g_end, w, dtype=np.float32)[None, :, None]
        else:
            grad = np.linspace(g_start, g_end, h, dtype=np.float32)[:, None, None]
        out *= grad

    # Diagonal shadow band
    if rng.random() < 0.35:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        slope = rng.uniform(-1.2, 1.2)
        thresh = rng.uniform(0.2 * w, 0.8 * w)
        shadow_mask = (xx + slope * yy) > thresh
        shadow_strength = rng.uniform(0.55, 0.82)
        out[shadow_mask] *= shadow_strength

    # Contrast and brightness jitter
    alpha = rng.uniform(0.72, 1.22)
    beta = rng.uniform(-22.0, 18.0)
    out = out * alpha + beta

    # Light dust speckles
    if rng.random() < 0.30:
        noise = np_rng.normal(0.0, rng.uniform(2.0, 6.0), size=out.shape).astype(np.float32)
        out += noise

    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_night_ir_mode(
    img: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Simulates night-time IR CCTV: grayscale/desaturated, retro-reflective bloom, sensor noise."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # IR retro-reflective glare / bloom hotspot
    if rng.random() < 0.75:
        gx = rng.uniform(0.15 * w, 0.85 * w)
        gy = rng.uniform(0.15 * h, 0.85 * h)
        rad_x = rng.uniform(0.20 * w, 0.55 * w)
        rad_y = rng.uniform(0.30 * h, 0.70 * h)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        hotspot = np.exp(-(((xx - gx) / max(1.0, rad_x)) ** 2 + ((yy - gy) / max(1.0, rad_y)) ** 2))
        bloom_gain = rng.uniform(35.0, 95.0)
        gray = gray + hotspot * bloom_gain

    # Poisson (shot) + Gaussian (readout) sensor noise
    scaled = np.clip(gray, 1.0, 255.0) / 255.0
    peak = rng.uniform(35.0, 110.0)
    poisson_noisy = (np_rng.poisson(scaled * peak) / peak) * 255.0
    gauss = np_rng.normal(0.0, rng.uniform(4.0, 13.0), size=gray.shape).astype(np.float32)
    ir = np.clip(poisson_noisy + gauss, 0.0, 255.0).astype(np.uint8)

    # Convert back to 3-channel BGR with optional subtle IR tint
    bgr = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.35:
        tint = np.array([rng.uniform(0.95, 1.04), rng.uniform(0.95, 1.02), rng.uniform(0.96, 1.05)], dtype=np.float32)
        bgr = np.clip(bgr.astype(np.float32) * tint[None, None, :], 0, 255).astype(np.uint8)
    return bgr


def _apply_scale_and_jpeg_artifacts(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulates distant pixelated CCTV crops (scale down to 60-160px wide & back) + JPEG artifacts."""
    h, w = img.shape[:2]
    out = img

    if rng.random() < 0.75:
        small_w = rng.randint(60, 160)
        small_h = max(16, int(round(h * (small_w / float(max(1, w))))))
        down = cv2.resize(out, (small_w, small_h), interpolation=cv2.INTER_AREA)
        up_interp = rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC))
        out = cv2.resize(down, (w, h), interpolation=up_interp)

    # JPEG compression artifacts (quality 35-90)
    jpeg_q = rng.randint(35, 90)
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            out = dec
    return out


def augment_plate(
    img: np.ndarray,
    spec: PlateSpec,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Applies the full CCTV day/night augmentation pipeline to a rendered plate crop."""
    out = _apply_perspective_and_rotation(img, rng, np_rng)
    out = _apply_lighting_and_weathering(out, rng, np_rng)
    if spec.is_ir:
        out = _apply_night_ir_mode(out, rng, np_rng)
    out = _apply_motion_and_defocus_blur(out, rng)
    out = _apply_scale_and_jpeg_artifacts(out, rng)
    return out


def split_two_line_strips(
    img: np.ndarray,
    aspect_threshold: float = SPLIT_STRIP_ASPECT_THRESHOLD,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Splits a 2-line plate crop into (top_strip, bottom_strip) if width/height < aspect_threshold.

    Matches the ``aspect_ratio < 2.2`` splitting logic used at inference time so the
    PaddleOCR recognition model trains on the exact strip shapes it sees in production.
    """
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return None
    if (float(w) / float(h)) >= aspect_threshold:
        return None
    mid = h // 2
    # Slight 4% vertical overlap avoids clipping ascenders/descenders near the seam
    pad = max(1, int(round(h * 0.04)))
    top_strip = img[: min(h, mid + pad), :]
    bot_strip = img[max(0, mid - pad) :, :]
    if top_strip.size == 0 or bot_strip.size == 0:
        return None
    return top_strip, bot_strip


def build_dictionary(
    *,
    strip_hyphens: bool,
    include_province_in_label: bool,
) -> List[str]:
    """Builds the PaddleOCR character dictionary covering all emitted label characters."""
    chars: List[str] = list(string.digits) + list(string.ascii_uppercase)
    if not strip_hyphens:
        chars.append("-")
    if include_province_in_label:
        chars.append(" ")
    return chars


def save_preview_grid(
    samples: Sequence[Tuple[np.ndarray, str]],
    out_path: Path,
    grid_rows: int = 5,
    grid_cols: int = 5,
    cell_w: int = 260,
    cell_h: int = 110,
) -> None:
    """Renders a 5x5 preview_grid.jpg showing sample plate crops and their ground-truth labels."""
    label_h = 24
    tile_h = cell_h + label_h
    canvas = np.full((grid_rows * tile_h, grid_cols * cell_w, 3), 24, dtype=np.uint8)

    for idx in range(min(len(samples), grid_rows * grid_cols)):
        r, c = divmod(idx, grid_cols)
        img, label = samples[idx]
        ih, iw = img.shape[:2]
        scale = min((cell_w - 12) / float(max(1, iw)), (cell_h - 12) / float(max(1, ih)))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

        x0 = c * cell_w
        y0 = r * tile_h
        cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + cell_w - 2, y0 + tile_h - 2), (60, 65, 75), 1)
        ox = x0 + (cell_w - nw) // 2
        oy = y0 + (cell_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(
            canvas,
            label,
            (x0 + 8, y0 + cell_h + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 225, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def generate_dataset(
    *,
    num_samples: int = 10000,
    out_dir: str | Path = "./datasets/sl_plates_synth",
    val_ratio: float = 0.1,
    ir_ratio: float = 0.3,
    two_line_ratio: float = 0.35,
    yellow_ratio: float = 0.35,
    province_ratio: float = 0.70,
    seed: int = 42,
    font_path: Optional[str] = None,
    export_split_strips: bool = True,
    strip_hyphens: bool = False,
    include_province_in_label: bool = False,
    save_preview: bool = False,
) -> Dict[str, object]:
    """Generates the synthetic Sri Lankan number plate dataset in PaddleOCR format."""
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0.0, 1.0)")

    out_root = Path(out_dir)
    train_img_dir = out_root / "images" / "train"
    val_img_dir = out_root / "images" / "val"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    fonts = FontProvider(font_path)

    # Deterministic train/val split
    num_val = int(round(num_samples * val_ratio))
    if val_ratio > 0.0 and num_samples >= 2:
        num_val = max(1, min(num_samples - 1, num_val))
    split_flags = ["val"] * num_val + ["train"] * (num_samples - num_val)
    rng.shuffle(split_flags)

    gt_lines: Dict[str, List[str]] = {"train": [], "val": []}
    preview_samples: List[Tuple[np.ndarray, str]] = []

    stats: Dict[str, object] = {
        "total_plates": num_samples,
        "seed": seed,
        "config": {
            "val_ratio": val_ratio,
            "ir_ratio": ir_ratio,
            "two_line_ratio": two_line_ratio,
            "yellow_ratio": yellow_ratio,
            "province_ratio": province_ratio,
            "export_split_strips": export_split_strips,
            "strip_hyphens": strip_hyphens,
            "include_province_in_label": include_province_in_label,
        },
        "splits": {"train": 0, "val": 0},
        "gt_entries": {"train": 0, "val": 0, "total": 0},
        "split_strips_exported": {"train": 0, "val": 0, "total": 0},
        "by_format": {"modern_3letter": 0, "modern_2letter": 0, "older_numeric": 0},
        "by_layout": {"single_line": 0, "two_line": 0},
        "by_color": {"white": 0, "yellow": 0},
        "by_lighting": {"day": 0, "ir_night": 0},
        "by_province": {"with_province": 0, "without_province": 0},
    }

    for idx in range(1, num_samples + 1):
        split = split_flags[idx - 1]
        img_dir = train_img_dir if split == "train" else val_img_dir

        spec = sample_plate_spec(
            rng,
            ir_ratio=ir_ratio,
            two_line_ratio=two_line_ratio,
            yellow_ratio=yellow_ratio,
            province_ratio=province_ratio,
        )

        clean = render_clean_plate(spec, fonts, rng)
        aug = augment_plate(clean, spec, rng, np_rng)

        fname = f"plate_{idx:06d}.jpg"
        cv2.imwrite(str(img_dir / fname), aug, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        label = spec.format_label(
            strip_hyphens=strip_hyphens,
            include_province=include_province_in_label,
        )
        gt_lines[split].append(f"{split}/{fname}\t{label}")

        if save_preview and len(preview_samples) < 25:
            preview_samples.append((aug, label))

        # Update stats
        stats["splits"][split] += 1  # type: ignore[index]
        stats["by_format"][spec.plate_format] += 1  # type: ignore[index]
        stats["by_layout"]["two_line" if spec.two_line else "single_line"] += 1  # type: ignore[index]
        stats["by_color"]["yellow" if spec.is_yellow else "white"] += 1  # type: ignore[index]
        stats["by_lighting"]["ir_night" if spec.is_ir else "day"] += 1  # type: ignore[index]
        stats["by_province"]["with_province" if spec.province else "without_province"] += 1  # type: ignore[index]

        # Export pre-split top/bottom strips for 2-line plates matching aspect_ratio < 2.2
        if export_split_strips and spec.two_line:
            strips = split_two_line_strips(aug, aspect_threshold=SPLIT_STRIP_ASPECT_THRESHOLD)
            if strips is not None:
                top_img, bot_img = strips
                top_name = f"plate_{idx:06d}_top.jpg"
                bot_name = f"plate_{idx:06d}_bot.jpg"
                cv2.imwrite(str(img_dir / top_name), top_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(img_dir / bot_name), bot_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

                top_label = spec.format_top_strip_label(include_province=include_province_in_label)
                bot_label = spec.format_bottom_strip_label()
                gt_lines[split].append(f"{split}/{top_name}\t{top_label}")
                gt_lines[split].append(f"{split}/{bot_name}\t{bot_label}")
                stats["split_strips_exported"][split] += 2  # type: ignore[index]

    stats["split_strips_exported"]["total"] = (  # type: ignore[index]
        stats["split_strips_exported"]["train"] + stats["split_strips_exported"]["val"]  # type: ignore[index]
    )
    stats["gt_entries"]["train"] = len(gt_lines["train"])  # type: ignore[index]
    stats["gt_entries"]["val"] = len(gt_lines["val"])  # type: ignore[index]
    stats["gt_entries"]["total"] = len(gt_lines["train"]) + len(gt_lines["val"])  # type: ignore[index]

    # Write PaddleOCR ground-truth label files (tab-separated, no header)
    (out_root / "rec_gt_train.txt").write_text("\n".join(gt_lines["train"]) + ("\n" if gt_lines["train"] else ""), encoding="utf-8")
    (out_root / "rec_gt_val.txt").write_text("\n".join(gt_lines["val"]) + ("\n" if gt_lines["val"] else ""), encoding="utf-8")

    # Write PaddleOCR character dictionary
    dict_chars = build_dictionary(
        strip_hyphens=strip_hyphens,
        include_province_in_label=include_province_in_label,
    )
    (out_root / "sl_plate_dict.txt").write_text("\n".join(dict_chars) + "\n", encoding="utf-8")

    # Write dataset summary statistics
    (out_root / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    # Optional 5x5 preview grid
    if save_preview and preview_samples:
        save_preview_grid(preview_samples, out_root / "preview_grid.jpg")

    return stats


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a commercial-safe 100% synthetic Sri Lankan number plate dataset for PaddleOCR.",
    )
    parser.add_argument("--num-samples", type=int, default=10000, help="Number of base plate crops to generate (default: 10000)")
    parser.add_argument("--out-dir", type=str, default="./datasets/sl_plates_synth", help="Output dataset directory")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (default: 0.1)")
    parser.add_argument("--ir-ratio", type=float, default=0.3, help="Fraction of night/IR augmented plates (default: 0.3)")
    parser.add_argument("--two-line-ratio", type=float, default=0.35, help="Fraction of 2-line square plates (default: 0.35)")
    parser.add_argument("--yellow-ratio", type=float, default=0.35, help="Fraction of yellow commercial plates (default: 0.35)")
    parser.add_argument("--province-ratio", type=float, default=0.70, help="Fraction of plates rendered with province prefix (default: 0.70)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--font-path", type=str, default=None, help="Path to condensed bold sans-serif .ttf/.otf font")
    parser.add_argument(
        "--export-split-strips",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also export pre-split top/bottom strips for 2-line plates (aspect < 2.2) (default: true)",
    )
    parser.add_argument(
        "--strip-hyphens",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strip hyphens from ground-truth labels (default: false)",
    )
    parser.add_argument(
        "--include-province-in-label",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include 2-letter province prefix in ground-truth labels (default: false)",
    )
    parser.add_argument(
        "--save-preview",
        action="store_true",
        default=False,
        help="Save a 5x5 preview_grid.jpg in --out-dir",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    stats = generate_dataset(
        num_samples=args.num_samples,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        ir_ratio=args.ir_ratio,
        two_line_ratio=args.two_line_ratio,
        yellow_ratio=args.yellow_ratio,
        province_ratio=args.province_ratio,
        seed=args.seed,
        font_path=args.font_path,
        export_split_strips=args.export_split_strips,
        strip_hyphens=args.strip_hyphens,
        include_province_in_label=args.include_province_in_label,
        save_preview=args.save_preview,
    )
    print(f"[SL-PLATES] Generated {stats['total_plates']} plates ({stats['gt_entries']['total']} total GT entries) -> {args.out_dir}")
    print(f"[SL-PLATES] Splits: {stats['splits']} | Formats: {stats['by_format']} | Layout: {stats['by_layout']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
