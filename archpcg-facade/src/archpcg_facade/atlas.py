from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from archpcg_contract import make_emissive_sign_material
from archpcg_facade.schemas import MediaScreenSpec, SignCopySpec


def _hex_to_rgb255(hex_str: str, fallback: Tuple[int, int, int] = (240, 200, 80)) -> Tuple[int, int, int]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except Exception:
        return fallback


def _blend_rgb(c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return (
        int(c0[0] * (1.0 - t) + c1[0] * t),
        int(c0[1] * (1.0 - t) + c1[1] * t),
        int(c0[2] * (1.0 - t) + c1[2] * t),
    )


_FONT_CACHE: Dict[Tuple[str, int], Tuple[ImageFont.FreeTypeFont, Optional[np.ndarray]]] = {}


def _candidate_font_paths(prefer_serif: bool = False) -> List[str]:
    win_fonts = Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts"
    # NOTE: Never use mingliub.ttc (MingLiU-ExtB lacks standard CJK unified ideographs -> renders tofu boxes!)
    names = (
        ["simsun.ttc", "msyhbd.ttc", "simhei.ttf", "arialbd.ttf"]
        if prefer_serif
        else ["msyhbd.ttc", "simhei.ttf", "msyh.ttc", "simsun.ttc", "arialbd.ttf"]
    )
    out: List[str] = []
    for fname in names:
        p = win_fonts / fname
        if p.exists():
            out.append(str(p))
    for p_str in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p_str).exists():
            out.append(p_str)
    return out


def _get_font_with_notdef(path: str, size: int) -> Tuple[ImageFont.FreeTypeFont, Optional[np.ndarray]]:
    key = (path, max(10, int(size)))
    if key not in _FONT_CACHE:
        f = ImageFont.truetype(path, size=key[1])
        try:
            nd = np.array(f.getmask("\u0378"))
        except Exception:
            nd = None
        _FONT_CACHE[key] = (f, nd)
    return _FONT_CACHE[key]


def _font_has_glyph(font: ImageFont.FreeTypeFont, notdef: Optional[np.ndarray], ch: str) -> bool:
    if ch.isspace():
        return True
    try:
        m = np.array(font.getmask(ch))
        if m.size == 0:
            return False
        if notdef is not None and m.shape == notdef.shape and np.array_equal(m, notdef):
            return False
        return True
    except Exception:
        return False


def _load_best_font_for_text(text: str, size: int, prefer_serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pick the first font that renders 100% of characters in `text` with ZERO tofu boxes."""
    paths = _candidate_font_paths(prefer_serif=prefer_serif)
    for fp in paths:
        try:
            f, nd = _get_font_with_notdef(fp, size)
            if all(_font_has_glyph(f, nd, ch) for ch in text):
                return f
        except Exception:
            continue
    if paths:
        try:
            return _get_font_with_notdef(paths[0], size)[0]
        except Exception:
            pass
    return ImageFont.load_default()


class SignAtlasSynthesizer:
    """Offline procedural 2D graphics & CJK/English signage synthesizer packed into one Texture Atlas.

    Supports both contemporary sleek modern styles (frameless dark LED, gradient pill, modern luxury)
    and regional styles (HK vibrant neon, historic wooden plaques), with zero-tofu CJK glyph verification.
    """

    def __init__(self, atlas_w: int = 2048, atlas_h: int = 2048, pad: int = 10) -> None:
        self.atlas_w = int(atlas_w)
        self.atlas_h = int(atlas_h)
        self.pad = int(pad)
        self.base_img = Image.new("RGB", (self.atlas_w, self.atlas_h), (24, 26, 32))
        self.emissive_img = Image.new("RGB", (self.atlas_w, self.atlas_h), (0, 0, 0))
        self._cur_x = self.pad
        self._cur_y = self.pad
        self._row_h = 0
        self.uv_rects: Dict[str, Tuple[float, float, float, float]] = {}
        self._content_dedup: Dict[Tuple, Tuple[float, float, float, float]] = {}

    def _alloc_slot(self, w: int, h: int) -> Tuple[int, int]:
        if self._cur_x + w + self.pad > self.atlas_w:
            self._cur_x = self.pad
            self._cur_y += self._row_h + self.pad
            self._row_h = 0
        if self._cur_y + h + self.pad > self.atlas_h:
            self._cur_x = self.pad
            self._cur_y = self.pad
            self._row_h = 0
        x, y = self._cur_x, self._cur_y
        self._cur_x += w + self.pad
        self._row_h = max(self._row_h, h)
        return x, y

    def _pixel_box_to_trimesh_uv(self, x0: int, y0: int, w: int, h: int) -> Tuple[float, float, float, float]:
        u0 = (x0 + 2) / self.atlas_w
        u1 = (x0 + w - 2) / self.atlas_w
        v_bottom = 1.0 - (y0 + h - 2) / self.atlas_h
        v_top = 1.0 - (y0 + 2) / self.atlas_h
        return (round(u0, 6), round(v_bottom, 6), round(u1, 6), round(v_top, 6))

    def _paste_tile(self, key: str, base_tile: Image.Image, em_tile: Image.Image) -> Tuple[float, float, float, float]:
        w, h = base_tile.size
        x, y = self._alloc_slot(w, h)
        self.base_img.paste(base_tile, (x, y))
        self.emissive_img.paste(em_tile, (x, y))
        rect = self._pixel_box_to_trimesh_uv(x, y, w, h)
        self.uv_rects[key] = rect
        return rect

    def add_sign_tile(
        self,
        key: str,
        copy_spec: SignCopySpec,
        vertical: bool = False,
    ) -> Tuple[float, float, float, float]:
        if key in self.uv_rects:
            return self.uv_rects[key]
        sig = (
            copy_spec.title,
            copy_spec.subtitle,
            copy_spec.style,
            copy_spec.bg_hex,
            copy_spec.fg_hex,
            copy_spec.accent_hex,
            bool(copy_spec.neon_border),
            bool(vertical),
        )
        if sig in self._content_dedup:
            self.uv_rects[key] = self._content_dedup[sig]
            return self.uv_rects[key]

        w, h = (240, 600) if vertical else (580, 210)
        bg = _hex_to_rgb255(copy_spec.bg_hex, (18, 24, 38))
        fg = _hex_to_rgb255(copy_spec.fg_hex, (248, 250, 252))
        acc = _hex_to_rgb255(copy_spec.accent_hex, (56, 189, 248))

        is_modern = copy_spec.style in (
            "modern_sleek_dark",
            "modern_gradient_pill",
            "modern_glass_gold",
            "mall_promo_cyber",
            "mall_luxury_gold",
            "corporate_minimal",
        )
        is_historic = copy_spec.style == "historic_wood_gold"
        is_dark_bg = (bg[0] * 0.299 + bg[1] * 0.587 + bg[2] * 0.114) < 115

        base_tile = Image.new("RGB", (w, h), bg)
        em_bg = (
            (int(bg[0] * 0.15), int(bg[1] * 0.15), int(bg[2] * 0.15))
            if is_dark_bg
            else (int(bg[0] * 0.60), int(bg[1] * 0.60), int(bg[2] * 0.60))
        )
        em_tile = Image.new("RGB", (w, h), em_bg)

        db = ImageDraw.Draw(base_tile)
        de = ImageDraw.Draw(em_tile)

        if is_modern:
            # Contemporary sleek styling: subtle gradient + single modern accent bar (NO classical double box!)
            if copy_spec.style in ("modern_gradient_pill", "mall_promo_cyber"):
                bg2 = _blend_rgb(bg, acc, 0.32)
                for py in range(h):
                    col = _blend_rgb(bg, bg2, py / max(1, h - 1))
                    db.line([(0, py), (w, py)], fill=col)
                if not vertical:
                    db.rounded_rectangle([14, 14, w - 15, h - 15], radius=28, outline=acc, width=6)
                    de.rounded_rectangle([14, 14, w - 15, h - 15], radius=28, outline=acc, width=6)
                else:
                    db.rounded_rectangle([12, 12, w - 13, h - 13], radius=24, outline=acc, width=6)
                    de.rounded_rectangle([12, 12, w - 13, h - 13], radius=24, outline=acc, width=6)
            elif copy_spec.style in ("modern_glass_gold", "mall_luxury_gold"):
                # Minimalist luxury flagship: sleek obsidian background + thin top/bottom gold light bars
                if not vertical:
                    db.rectangle([24, 12, w - 24, 18], fill=acc)
                    db.rectangle([24, h - 18, w - 24, h - 12], fill=acc)
                    de.rectangle([24, 12, w - 24, 18], fill=acc)
                    de.rectangle([24, h - 18, w - 24, h - 12], fill=acc)
                else:
                    db.rectangle([12, 24, 18, h - 24], fill=acc)
                    db.rectangle([w - 18, 24, w - 12, h - 24], fill=acc)
                    de.rectangle([12, 24, 18, h - 24], fill=acc)
                    de.rectangle([w - 18, 24, w - 12, h - 24], fill=acc)
            else:
                # modern_sleek_dark / corporate_minimal: frameless matte panel + bold glowing left/bottom accent strip
                if not vertical:
                    db.rectangle([0, h - 12, w, h], fill=acc)
                    db.rectangle([0, 0, 14, h], fill=acc)
                    de.rectangle([0, h - 12, w, h], fill=acc)
                    de.rectangle([0, 0, 14, h], fill=acc)
                else:
                    db.rectangle([0, 0, w, 14], fill=acc)
                    db.rectangle([0, h - 14, w, h], fill=acc)
                    de.rectangle([0, 0, w, 14], fill=acc)
                    de.rectangle([0, h - 14, w, h], fill=acc)
        else:
            # Regional HK neon / historic plaque framing
            bw = 10 if copy_spec.neon_border else 8
            db.rectangle([6, 6, w - 7, h - 7], outline=acc, width=bw)
            db.rectangle([20, 20, w - 21, h - 21], outline=fg, width=4)
            if copy_spec.neon_border:
                de.rectangle([6, 6, w - 7, h - 7], outline=acc, width=bw)
                de.rectangle([20, 20, w - 21, h - 21], outline=fg, width=4)
            else:
                de.rectangle([8, 8, w - 9, h - 9], outline=tuple(int(c * 0.55) for c in acc), width=5)

        title = copy_spec.title.strip()
        sub = copy_spec.subtitle.strip()
        prefer_serif = is_historic

        if vertical:
            chars = list(title)[:8]
            n_ch = max(1, len(chars))
            avail_h = h - (100 if sub else 64)
            fsize = max(30, min(78, int(avail_h / n_ch * 0.84)))
            font_t = _load_best_font_for_text(title, fsize, prefer_serif=prefer_serif)
            step_y = avail_h / n_ch
            start_y = 32
            for idx, ch in enumerate(chars):
                bbox = db.textbbox((0, 0), ch, font=font_t)
                cw = bbox[2] - bbox[0]
                ch_h = bbox[3] - bbox[1]
                tx = (w - cw) * 0.5 - bbox[0]
                ty = start_y + idx * step_y + (step_y - ch_h) * 0.5 - bbox[1]
                db.text((tx + 2, ty + 2), ch, fill=(10, 12, 18), font=font_t)
                db.text((tx, ty), ch, fill=fg, font=font_t)
                de.text((tx, ty), ch, fill=fg, font=font_t)

            if sub:
                font_s = _load_best_font_for_text(sub, 20, prefer_serif=False)
                sb = db.textbbox((0, 0), sub[:14], font=font_s)
                sw = sb[2] - sb[0]
                sx = (w - sw) * 0.5 - sb[0]
                sy = h - 56
                db.text((sx, sy), sub[:14], fill=acc, font=font_s)
                de.text((sx, sy), sub[:14], fill=acc, font=font_s)
        else:
            n_ch = max(1, len(title))
            fsize = max(36, min(92, int((w - 64) / max(n_ch * 0.90, 2.8))))
            font_t = _load_best_font_for_text(title, fsize, prefer_serif=prefer_serif)
            tb = db.textbbox((0, 0), title, font=font_t)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            if tw > w - 52:
                fsize = max(24, int(fsize * (w - 56) / max(tw, 1)))
                font_t = _load_best_font_for_text(title, fsize, prefer_serif=prefer_serif)
                tb = db.textbbox((0, 0), title, font=font_t)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = (w - tw) * 0.5 - tb[0]
            ty = ((h - (44 if sub else 0)) - th) * 0.5 - tb[1]
            db.text((tx + 2, ty + 2), title, fill=(10, 12, 18), font=font_t)
            db.text((tx, ty), title, fill=fg, font=font_t)
            de.text((tx, ty), title, fill=fg, font=font_t)

            if sub:
                font_s = _load_best_font_for_text(sub, 24, prefer_serif=False)
                sb = db.textbbox((0, 0), sub[:24], font=font_s)
                sw = sb[2] - sb[0]
                sx = (w - sw) * 0.5 - sb[0]
                sy = h - 56
                db.text((sx, sy), sub[:24], fill=acc, font=font_s)
                de.text((sx, sy), sub[:24], fill=acc, font=font_s)

        if copy_spec.neon_border or is_modern:
            glow = em_tile.filter(ImageFilter.GaussianBlur(radius=3))
            em_tile = Image.blend(em_tile, glow, alpha=0.30)

        rect = self._paste_tile(key, base_tile, em_tile)
        self._content_dedup[sig] = rect
        return rect

    def add_media_screen_tile(
        self,
        key: str,
        screen: MediaScreenSpec,
    ) -> Tuple[float, float, float, float]:
        if key in self.uv_rects:
            return self.uv_rects[key]

        w, h = 640, 360
        palettes = {
            "cyber_blue": ((8, 16, 42), (16, 86, 168), (0, 229, 255), (244, 114, 182)),
            "luxury_gold": ((16, 14, 20), (54, 42, 24), (245, 208, 108), (255, 245, 214)),
            "vivid_coral": ((24, 10, 30), (138, 28, 86), (255, 107, 107), (255, 217, 61)),
            "emerald_tech": ((6, 26, 24), (14, 96, 84), (52, 211, 153), (167, 243, 208)),
        }
        c0, c1, c_hi, c_acc = palettes.get(screen.theme, palettes["cyber_blue"])

        base_tile = Image.new("RGB", (w, h), c0)
        db = ImageDraw.Draw(base_tile)
        for y in range(h):
            db.line([(0, y), (w, y)], fill=_blend_rgb(c0, c1, y / max(1, h - 1)))

        for gx in range(0, w, 40):
            db.line([(gx, 0), (gx, h)], fill=tuple(int(c * 0.40) for c in c_hi), width=1)
        for gy in range(0, h, 40):
            db.line([(0, gy), (w, gy)], fill=tuple(int(c * 0.40) for c in c_hi), width=1)

        db.ellipse([w - 230, 36, w - 42, 224], outline=c_acc, width=10)
        db.ellipse([w - 196, 70, w - 76, 190], outline=c_hi, width=6)
        db.polygon([(28, h - 32), (160, h - 32), (190, h - 68), (28, h - 68)], fill=c_acc)
        db.rectangle([10, 10, w - 11, h - 11], outline=c_hi, width=6)

        hl = screen.headline.strip()[:20]
        sl = screen.subline.strip()[:34]
        f_hl = _load_best_font_for_text(hl, 56, prefer_serif=False)
        hb = db.textbbox((0, 0), hl, font=f_hl)
        if (hb[2] - hb[0]) > w - 80:
            f_hl = _load_best_font_for_text(hl, 38, prefer_serif=False)
        db.text((40, 82), hl, fill=(255, 255, 255), font=f_hl)

        f_sl = _load_best_font_for_text(sl, 24, prefer_serif=False)
        db.text((42, 168), sl, fill=c_hi, font=f_sl)
        db.text((42, h - 62), "LIVE 3D", fill=(12, 14, 20), font=_load_best_font_for_text("LIVE 3D", 24))

        em_tile = base_tile.copy()
        return self._paste_tile(key, base_tile, em_tile)

    def build_atlas_material(self, mode: str = "day"):
        return make_emissive_sign_material(
            base_texture=self.base_img,
            emissive_texture=self.emissive_img,
            tint_hex="#FFFFFF",
            day_emissive=0.18,
            night_emissive=2.4,
            mode=mode,  # type: ignore[arg-type]
        )
