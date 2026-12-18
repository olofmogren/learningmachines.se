#!/usr/bin/env python3
"""Pull speaker headshots from learningmachines/history/ and build a 3x3 mosaic."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from io import BytesIO
import math
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urljoin, urlparse

from bs4 import BeautifulSoup
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps
import requests

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[-_]+")
EXCLUDE_RE = re.compile(r"(logo|icon|favicon|badge|sprite|banner)", re.IGNORECASE)
GENERIC_ALTS = {"", "photo", "headshot", "speaker", "image", "avatar", "portrait"}
USER_AGENT = "LearningMachinesMosaic/1.0"


@dataclass
class Candidate:
    source: str
    is_url: bool
    seminar_date: date | None
    name: str
    priority: int


def parse_date(path_str: str) -> date | None:
    match = DATE_RE.search(path_str)
    if not match:
        return None
    try:
        return date.fromisoformat(match.group(1))
    except ValueError:
        return None


def extract_name(alt: str | None, stem: str) -> str:
    cleaned_alt = " ".join((alt or "").split())
    if cleaned_alt.lower() not in GENERIC_ALTS:
        return cleaned_alt
    slug = DATE_PREFIX_RE.sub("", stem)
    return re.sub(r"[-_]+", " ", slug).strip().title()


def pick_img_src(tag) -> str | None:
    for attr in ("src", "data-src"):
        val = tag.get(attr)
        if val and val.strip():
            return val.strip()
    srcset = tag.get("srcset")
    if srcset:
        parts = [entry.strip().split()[0] for entry in srcset.split(",") if entry.strip()]
        if parts:
            return parts[-1]
    return None


def classify_candidate(path_str: str, seminar_date: date | None) -> int | None:
    lower = path_str.lower()
    is_speaker_path = "/speakers/" in lower or lower.startswith("speakers/")
    if is_speaker_path and seminar_date:
        return 0
    if seminar_date:
        return 1
    if is_speaker_path:
        return 2
    if EXCLUDE_RE.search(Path(lower).name):
        return None
    return 3


def candidates_from_html(
    html: str,
    base_url: str | None = None,
    html_dir: Path | None = None,
    site_root: Path | None = None,
) -> list[Candidate]:
    soup = BeautifulSoup(html, "html.parser")
    seen: set[str] = set()
    found: list[Candidate] = []

    for img in soup.find_all("img"):
        raw_src = pick_img_src(img)
        if not raw_src or raw_src.startswith("data:"):
            continue

        raw_path = unquote(urlparse(raw_src).path)
        ext = Path(raw_path).suffix.lower()
        if ext and ext not in IMAGE_EXTS:
            continue

        if base_url is not None:
            resolved = urljoin(base_url, raw_src)
            resolved_path = unquote(urlparse(resolved).path)
            dedupe_key = resolved_path
            is_url = True
        else:
            assert html_dir is not None
            local_img = resolve_local_image(raw_src, html_dir, site_root)
            if local_img is None:
                continue
            resolved = str(local_img)
            resolved_path = resolved
            dedupe_key = resolved
            is_url = False

        if dedupe_key in seen:
            continue

        seminar_date = parse_date(resolved_path)
        priority = classify_candidate(resolved_path, seminar_date)
        if priority is None:
            continue

        seen.add(dedupe_key)
        name = extract_name(img.get("alt"), Path(resolved_path).stem)
        found.append(
            Candidate(
                source=resolved,
                is_url=is_url,
                seminar_date=seminar_date,
                name=name,
                priority=priority,
            )
        )

    return found


def resolve_local_image(raw_src: str, html_dir: Path, site_root: Path | None) -> Path | None:
    clean_path = unquote(urlparse(raw_src).path)
    if clean_path.startswith("/"):
        rel = clean_path.lstrip("/")
        roots = [site_root] if site_root else list(html_dir.parents)
        for root in roots:
            candidate = root / rel
            if candidate.is_file():
                return candidate.resolve()
        return None
    candidate = (html_dir / clean_path).resolve()
    return candidate if candidate.is_file() else None


def candidates_from_dir(directory: Path) -> list[Candidate]:
    found: list[Candidate] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        seminar_date = parse_date(str(path))
        priority = classify_candidate(str(path), seminar_date)
        if priority is None:
            continue
        found.append(
            Candidate(
                source=str(path.resolve()),
                is_url=False,
                seminar_date=seminar_date,
                name=extract_name(None, path.stem),
                priority=priority,
            )
        )
    return found


def gather_candidates(source: str, site_root: Path | None, session: requests.Session) -> list[Candidate]:
    if source.startswith(("http://", "https://")):
        resp = session.get(source, timeout=20)
        resp.raise_for_status()
        return candidates_from_html(resp.text, base_url=resp.url)

    path = Path(source).expanduser()
    if path.is_file():
        html = path.read_text(encoding="utf-8")
        return candidates_from_html(html, html_dir=path.parent.resolve(), site_root=site_root)
    if path.is_dir():
        index_html = path / "index.html"
        if index_html.is_file():
            html = index_html.read_text(encoding="utf-8")
            return candidates_from_html(html, html_dir=path.resolve(), site_root=site_root)
        return candidates_from_dir(path)

    raise FileNotFoundError(
        f"'{source}' does not exist locally and is not an http(s):// URL. "
        "Pass the full URL (e.g. https://example.com/learningmachines/history/) "
        "or the path to your local built history/ directory."
    )


def load_image(candidate: Candidate, session: requests.Session) -> Image.Image:
    if candidate.is_url:
        resp = session.get(candidate.source, timeout=20)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content))
    return Image.open(candidate.source)


def prepare_tile(
    img: Image.Image,
    tile_size: int,
    bg_rgb: tuple[int, int, int],
    crop_y: float,
) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        backdrop = Image.new("RGBA", rgba.size, bg_rgb + (255,))
        img = Image.alpha_composite(backdrop, rgba).convert("RGB")
    else:
        img = img.convert("RGB")

    return ImageOps.fit(
        img,
        (tile_size, tile_size),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, crop_y),
    )


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        )
        if bold
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        )
    )
    for font_path in paths:
        if Path(font_path).is_file():
            return ImageFont.truetype(font_path, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    if draw.textbbox((0, 0), text, font=font)[2] <= max_width:
        return text
    trimmed = text
    while len(trimmed) > 3:
        trimmed = trimmed[:-1].rstrip()
        candidate = trimmed + "…"
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            return candidate
    return text


def add_label(tile: Image.Image, name: str, seminar_date: date | None) -> Image.Image:
    size = tile.size[0]
    pad = max(8, size // 32)
    name_font = load_font(max(12, size // 22), bold=True)
    date_font = load_font(max(10, size // 28), bold=False)

    overlay = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    has_date = seminar_date is not None
    bar_height = int(size * (0.16 if has_date else 0.11))
    bar_top = size - bar_height
    draw.rectangle((0, bar_top, size, size), fill=(15, 23, 42, 195))

    max_w = size - 2 * pad
    display_name = fit_text(draw, name, name_font, max_w)
    name_y = bar_top + int(bar_height * (0.16 if has_date else 0.25))
    draw.text((pad, name_y), display_name, font=name_font, fill=(255, 255, 255, 255))

    if seminar_date is not None:
        date_y = name_y + int(name_font.size * 1.25) if hasattr(name_font, "size") else name_y + 18
        draw.text((pad, date_y), seminar_date.isoformat(), font=date_font, fill=(203, 213, 225, 255))

    return Image.alpha_composite(tile.convert("RGBA"), overlay).convert("RGB")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pull speaker headshots from learningmachines/history/ and create a mosaic."
    )
    parser.add_argument(
        "source",
        help="Full URL (e.g. https://example.com/learningmachines/history/) or local path.",
    )
    parser.add_argument("-o", "--output", default="learning_machines_mosaic.png", help="Output image path.")
    parser.add_argument("-n", "--count", type=int, default=9, help="Number of seminars to include (default: 9).")
    parser.add_argument("--cols", type=int, default=3, help="Grid columns (default: 3).")
    parser.add_argument("--tile-size", type=int, default=400, help="Square tile size in pixels (default: 400).")
    parser.add_argument("--gap", type=int, default=12, help="Gap and outer border in pixels (default: 12).")
    parser.add_argument("--bg", default="#ffffff", help="Background hex color (default: #ffffff).")
    parser.add_argument(
        "--crop-y",
        type=float,
        default=0.22,
        help="Vertical crop anchor from 0.0 (top) to 1.0 (bottom) to keep heads framed (default: 0.22).",
    )
    parser.add_argument(
        "--labels",
        action="store_true",
        help="Overlay speaker name and seminar date along the bottom of each tile.",
    )
    parser.add_argument(
        "--chronological",
        action="store_true",
        help="Order the selected seminars oldest-to-newest (default: newest-first).",
    )
    parser.add_argument(
        "--include-future",
        action="store_true",
        help="Do not filter out seminars dated after today.",
    )
    parser.add_argument(
        "--site-root",
        type=Path,
        default=None,
        help="Site root for resolving local /assets/... paths (auto-detected if omitted).",
    )
    args = parser.parse_args()

    if args.cols <= 0 or args.count <= 0:
        parser.error("--cols and --count must be positive integers.")

    bg_rgb = ImageColor.getrgb(args.bg)[:3]

    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        try:
            candidates = gather_candidates(args.source, args.site_root, session)
        except Exception as exc:
            print(f"Error reading source: {exc}", file=sys.stderr)
            return 1

        if not candidates:
            print("No speaker images found.", file=sys.stderr)
            return 1

        # Prefer dated /speakers/ photos over generic fallback images.
        preferred = [c for c in candidates if c.priority < 3]
        if preferred:
            candidates = preferred

        if not args.include_future:
            today = date.today()
            candidates = [c for c in candidates if c.seminar_date is None or c.seminar_date <= today]

        # Sort newest-first when dates exist; preserve page order for undated entries.
        has_dates = any(c.seminar_date is not None for c in candidates)
        if has_dates:
            candidates.sort(key=lambda c: (c.seminar_date is not None, c.seminar_date or date.min), reverse=True)

        selected: list[tuple[Candidate, Image.Image]] = []
        for cand in candidates:
            if len(selected) >= args.count:
                break
            try:
                img = load_image(cand, session)
                tile = prepare_tile(img, args.tile_size, bg_rgb, args.crop_y)
                if args.labels:
                    tile = add_label(tile, cand.name, cand.seminar_date)
                selected.append((cand, tile))
                print(f"[{len(selected)}/{args.count}] {cand.seminar_date or 'undated'}  {cand.name}  ({cand.source})")
            except Exception as exc:
                print(f"[Skipping] Could not load {cand.source}: {exc}", file=sys.stderr)

    if not selected:
        print("Failed to load any headshot images.", file=sys.stderr)
        return 1

    if args.chronological and has_dates:
        selected.sort(key=lambda pair: pair[0].seminar_date or date.min)

    cols = args.cols
    rows = math.ceil(len(selected) / cols)
    width = cols * args.tile_size + (cols + 1) * args.gap
    height = rows * args.tile_size + (rows + 1) * args.gap
    canvas = Image.new("RGB", (width, height), bg_rgb)

    for idx, (_, tile) in enumerate(selected):
        row, col = divmod(idx, cols)
        x = args.gap + col * (args.tile_size + args.gap)
        y = args.gap + row * (args.tile_size + args.gap)
        canvas.paste(tile, (x, y))

    out_path = Path(args.output)
    if out_path.suffix.lower() in {".jpg", ".jpeg"}:
        canvas.save(out_path, quality=92, optimize=True)
    else:
        canvas.save(out_path)

    print(f"Saved {len(selected)}-tile mosaic ({width}x{height}) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
