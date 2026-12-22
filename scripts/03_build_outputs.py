#!/usr/bin/env python3
"""
步骤三：多模态对比成品生成
读取 data/wayback_raw/ 与 data/manual_gep/ 中的历史影像，生成：
  1. outputs/compare_grid.png     (300 DPI 高清网格对比图，含年份角标、比例尺、指北针)
  2. outputs/compare_slider.html  (单文件交互式卷帘对比网页，支持任意两期切换、缩放和平移)
  3. outputs/timelapse.mp4        (1080p/2K 平滑交叉淡入淡出对比视频)
  4. outputs/timelapse.gif        (轻量化对比动图)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon as MplPolygon, Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_outputs")


# ---------------------------------------------------------------------------
# Font helpers (CJK-safe on macOS / Linux / Windows)
# ---------------------------------------------------------------------------
def configure_matplotlib_font() -> str:
    preferred = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti TC",
        "STHeiti",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def load_pil_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Load & Sort Imagery
# ---------------------------------------------------------------------------
def parse_date_key(stem: str) -> tuple[str, str]:
    """
    Returns (sort_key, display_label).
    '2014-02-20' -> ('2014-02-20', '2014-02')
    '2005'       -> ('2005-06-15', '2005')
    """
    m_full = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", stem)
    if m_full:
        return stem, f"{m_full.group(1)}-{m_full.group(2)}"
    m_ym = re.match(r"^(\d{4})-(\d{2})$", stem)
    if m_ym:
        return f"{stem}-15", stem
    m_y = re.match(r"^(\d{4})$", stem)
    if m_y:
        return f"{stem}-06-15", stem
    return stem, stem


def load_imagery_items(project_dir: Path) -> list[dict[str, Any]]:
    wayback_dir = project_dir / "data" / "wayback_raw"
    manual_dir = project_dir / "data" / "manual_gep"

    # Load verified satellite capture dates & attributions from metadata files if present
    meta_by_file: dict[str, dict[str, Any]] = {}
    wb_meta_path = wayback_dir / "metadata.json"
    if wb_meta_path.exists():
        try:
            meta = json.loads(wb_meta_path.read_text(encoding="utf-8"))
            for rec in meta.get("selected_releases", []):
                if rec.get("file"):
                    meta_by_file[f"wayback/{rec['file']}"] = rec
        except Exception as exc:
            logger.warning("读取 metadata.json 失败: %s", exc)

    gep_meta_path = manual_dir / "metadata_gep.json"
    if gep_meta_path.exists():
        try:
            gep_list = json.loads(gep_meta_path.read_text(encoding="utf-8"))
            if isinstance(gep_list, list):
                for rec in gep_list:
                    if rec.get("file"):
                        meta_by_file[f"manual_gep/{rec['file']}"] = rec
        except Exception as exc:
            logger.warning("读取 metadata_gep.json 失败: %s", exc)

    items: list[dict[str, Any]] = []
    for source_tag, folder in [("wayback", wayback_dir), ("manual_gep", manual_dir)]:
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")):
            sort_key, short_label = parse_date_key(p.stem)
            full_label = f"{p.stem} ({'Google Earth' if source_tag == 'manual_gep' else 'Wayback'})"
            attribution = "Google Earth, Image © CNES / Airbus" if source_tag == "manual_gep" else "Esri World Imagery Wayback"
            rec = meta_by_file.get(f"{source_tag}/{p.name}")
            if rec:
                if rec.get("capture_short"):
                    sort_key = rec.get("capture_sort", sort_key)
                    short_label = rec["capture_short"]
                    full_label = rec.get("capture_label", short_label)
                elif rec.get("capture_date"):
                    sort_key, short_label = parse_date_key(rec["capture_date"])
                    full_label = f"{rec['capture_date']} (Google Earth / CNES·Airbus)"
                if rec.get("attribution"):
                    attribution = rec["attribution"]
            items.append(
                {
                    "path": p,
                    "stem": p.stem,
                    "sort_key": sort_key,
                    "short_label": short_label,
                    "full_label": full_label,
                    "source": source_tag,
                    "attribution": attribution,
                }
            )

    items.sort(key=lambda x: x["sort_key"])
    if not items:
        raise RuntimeError("未在 data/wayback_raw/ 或 data/manual_gep/ 中找到任何影像文件，请先运行 01_fetch_wayback.py。")

    # Determine canonical target size from first wayback image (or first image)
    ref_item = next((it for it in items if it["source"] == "wayback"), items[0])
    with Image.open(ref_item["path"]) as ref_img:
        ref_size = ref_img.size

    for it in items:
        with Image.open(it["path"]) as im:
            rgb = im.convert("RGB")
            if rgb.size != ref_size:
                logger.info("将 %s 从 %s 缩放至基准尺寸 %s", it["path"].name, rgb.size, ref_size)
                rgb = rgb.resize(ref_size, Image.Resampling.LANCZOS)
            it["image"] = rgb

    logger.info("共加载 %d 期影像（基准尺寸 %d×%d）: %s", len(items), ref_size[0], ref_size[1], [i["full_label"] for i in items])
    return items


# ---------------------------------------------------------------------------
# 1. Compare Grid (300 DPI PNG)
# ---------------------------------------------------------------------------
def choose_grid_shape(n: int) -> tuple[int, int]:
    if n <= 2:
        return 1, n
    if n <= 4:
        return 2, 2
    if n <= 6:
        return 2, 3
    if n <= 8:
        return 2, 4
    if n <= 9:
        return 3, 3
    cols = 4
    rows = math.ceil(n / cols)
    return rows, cols


def build_compare_grid(items: list[dict[str, Any]], cfg: dict[str, Any], out_path: Path) -> None:
    font_used = configure_matplotlib_font()
    logger.info("正在生成高清网格对比图（字体: %s, DPI: %d）...", font_used, cfg["outputs"]["grid_dpi"])

    roi = cfg["roi"]
    center_lat = (float(roi["min_lat"]) + float(roi["max_lat"])) / 2.0
    roi_width_km = (float(roi["max_lon"]) - float(roi["min_lon"])) * 111.320 * math.cos(math.radians(center_lat))

    n = len(items)
    rows, cols = choose_grid_shape(n)
    img_w, img_h = items[0]["image"].size
    aspect = img_w / img_h

    panel_w_in = 4.6
    panel_h_in = panel_w_in / aspect
    fig_w = cols * panel_w_in + 0.8
    fig_h = rows * panel_h_in + 1.55  # space for header & footer

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#0f172a")
    gs = fig.add_gridspec(
        rows,
        cols,
        left=0.025,
        right=0.975,
        top=1.0 - (0.72 / fig_h),
        bottom=0.72 / fig_h,
        wspace=0.04,
        hspace=0.06,
    )

    # Title
    date_span = f"{items[0]['short_label']} — {items[-1]['short_label']}"
    fig.text(
        0.025,
        1.0 - (0.30 / fig_h),
        f"{cfg.get('project_name', '陕西省宝鸡市麟游县历史高清遥感影像对比')}  ({date_span})",
        color="#f8fafc",
        fontsize=16,
        fontweight="bold",
        va="center",
        ha="left",
    )
    fig.text(
        0.025,
        1.0 - (0.55 / fig_h),
        f"研究区：{roi.get('name', '')}  |  WGS84: {roi['min_lon']:.3f}°E–{roi['max_lon']:.3f}°E, {roi['min_lat']:.3f}°N–{roi['max_lat']:.3f}°N",
        color="#94a3b8",
        fontsize=9.5,
        va="center",
        ha="left",
    )

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = fig.add_subplot(gs[r, c])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(0.9)

        if idx < n:
            item = items[idx]
            ax.imshow(np.asarray(item["image"]))
            ax.set_xlim(0, img_w)
            ax.set_ylim(img_h, 0)

            # Semi-transparent badge in top-left corner
            label_text = item["short_label"]
            ax.text(
                0.025,
                0.96,
                label_text,
                transform=ax.transAxes,
                fontsize=11.5,
                fontweight="bold",
                color="#ffffff",
                va="top",
                ha="left",
                bbox=dict(
                    boxstyle="round,pad=0.32,rounding_size=0.18",
                    facecolor=(0.05, 0.09, 0.16, 0.78),
                    edgecolor=(1.0, 1.0, 1.0, 0.25),
                    linewidth=0.8,
                ),
            )
        else:
            ax.set_facecolor("#0f172a")
            for spine in ax.spines.values():
                spine.set_visible(False)

    # Footer axis for scale bar + north arrow + attribution
    footer_ax = fig.add_axes([0.025, 0.012, 0.95, 0.56 / fig_h])
    footer_ax.set_xlim(0, 1)
    footer_ax.set_ylim(0, 1)
    footer_ax.axis("off")

    # Compute real scale bar proportional to one subplot's width in figure coordinates
    subplot_width_norm = (1.0 - 0.04 * (cols - 1) / cols) / cols
    # Choose a nice round scale bar length in km (e.g., 2 km or 3 km)
    nice_km_options = [0.5, 1, 2, 3, 5, 10]
    scale_km = min(nice_km_options, key=lambda k: abs(k / roi_width_km - 0.28))
    bar_len_norm = (scale_km / roi_width_km) * subplot_width_norm

    bar_x0 = 0.005
    bar_y = 0.42
    bar_h = 0.14
    # Alternating black/white segments (2 segments)
    seg_w = bar_len_norm / 2.0
    footer_ax.add_patch(Rectangle((bar_x0, bar_y), seg_w, bar_h, facecolor="#f8fafc", edgecolor="#e2e8f0", linewidth=0.9))
    footer_ax.add_patch(Rectangle((bar_x0 + seg_w, bar_y), seg_w, bar_h, facecolor="#334155", edgecolor="#e2e8f0", linewidth=0.9))
    footer_ax.text(bar_x0, bar_y - 0.08, "0", color="#cbd5e1", fontsize=8.5, ha="center", va="top")
    footer_ax.text(bar_x0 + seg_w, bar_y - 0.08, f"{scale_km / 2:g}", color="#cbd5e1", fontsize=8.5, ha="center", va="top")
    footer_ax.text(bar_x0 + bar_len_norm, bar_y - 0.08, f"{scale_km:g} km", color="#f8fafc", fontsize=8.5, fontweight="bold", ha="center", va="top")
    has_gep = any(it["source"] == "manual_gep" for it in items)
    src_note = (
        f"Esri World Imagery Wayback (z={cfg['wayback']['zoom']}) & Google Earth (Image © CNES / Airbus)"
        if has_gep
        else f"Esri World Imagery Wayback (z={cfg['wayback']['zoom']})"
    )
    footer_ax.text(
        bar_x0 + bar_len_norm + 0.02,
        bar_y + bar_h / 2.0,
        f"单幅东西宽 ≈ {roi_width_km:.2f} km  |  数据源：{src_note}",
        color="#94a3b8",
        fontsize=8.5,
        va="center",
        ha="left",
    )

    # North Arrow on the right side of footer
    nx_c = 0.975
    ny_b = 0.16
    ny_t = 0.72
    half_w = 0.0085
    left_tri = MplPolygon(
        [[nx_c, ny_t], [nx_c - half_w, ny_b], [nx_c, ny_b + 0.14]],
        closed=True,
        facecolor="#f8fafc",
        edgecolor="#f8fafc",
        linewidth=0.7,
    )
    right_tri = MplPolygon(
        [[nx_c, ny_t], [nx_c + half_w, ny_b], [nx_c, ny_b + 0.14]],
        closed=True,
        facecolor="#475569",
        edgecolor="#f8fafc",
        linewidth=0.7,
    )
    footer_ax.add_patch(left_tri)
    footer_ax.add_patch(right_tri)
    footer_ax.text(nx_c, ny_t + 0.06, "N", color="#f8fafc", fontsize=10, fontweight="bold", ha="center", va="bottom")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(cfg["outputs"]["grid_dpi"]), facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("已生成 %s (%.2f MB)", out_path, out_path.stat().st_size / 1e6)


# ---------------------------------------------------------------------------
# 2. Interactive Split-Screen Slider HTML
# ---------------------------------------------------------------------------
def image_to_data_uri(img: Image.Image, max_width: int = 2000, quality: int = 88) -> str:
    w, h = img.size
    if w > max_width:
        new_h = int(round(h * max_width / w))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def save_web_jpeg(img: Image.Image, dest_path: Path, max_width: int = 1800, quality: int = 84) -> None:
    w, h = img.size
    if w > max_width:
        new_h = int(round(h * max_width / w))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="JPEG", quality=quality, optimize=True, progressive=True)


def build_compare_slider_html(
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    out_path: Path,
    inline_base64: bool = True,
    assets_dir: Path | None = None,
) -> None:
    mode_desc = "单文件离线版" if inline_base64 else "轻量按需加载在线版"
    logger.info("正在生成交互式卷帘对比网页（%s）...", mode_desc)
    max_w = int(cfg["outputs"].get("slider_max_width", 2000 if inline_base64 else 1800))
    quality = int(cfg["outputs"].get("slider_jpeg_quality", 88 if inline_base64 else 84))

    layers = []
    for it in items:
        if inline_base64:
            src = image_to_data_uri(it["image"], max_width=max_w, quality=quality)
        else:
            assert assets_dir is not None
            jpg_name = f"{it['stem']}.jpg"
            save_web_jpeg(it["image"], assets_dir / jpg_name, max_width=max_w, quality=quality)
            src = f"assets/images/{jpg_name}"
        layers.append(
            {
                "id": it["stem"],
                "label": it["full_label"],
                "short": it["short_label"],
                "attribution": it.get("attribution", ""),
                "src": src,
            }
        )

    roi = cfg["roi"]
    title = cfg.get("project_name", "陕西省宝鸡市麟游县历史高清遥感影像对比")
    subtitle = f"{roi.get('name', '')} | WGS84: {roi['min_lon']}°E–{roi['max_lon']}°E, {roi['min_lat']}°N–{roi['max_lat']}°N"
    layers_json = json.dumps(layers, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
<title>{title} — 交互式卷帘对比</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel-elev: #1e293b;
    --border: #1f2937;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }}
  html, body {{
    width: 100%; height: 100%; height: 100dvh; overflow: hidden;
    overscroll-behavior: none;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", Arial, sans-serif;
  }}
  .app {{
    display: flex; flex-direction: column;
    width: 100%; height: 100%; height: 100dvh;
  }}

  /* Header */
  header {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px 14px; padding: 10px 16px;
    background: var(--panel); border-bottom: 1px solid var(--border);
    z-index: 20; flex-shrink: 0;
  }}
  .title-box {{ min-width: 0; }}
  .title-box h1 {{
    font-size: 16px; font-weight: 700; letter-spacing: 0.2px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .title-box p {{
    font-size: 12px; color: var(--muted); margin-top: 2px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}

  /* Date & action controls */
  .controls {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }}
  .date-pair {{
    display: flex; align-items: center; gap: 6px;
  }}
  .select-wrap {{
    position: relative; display: flex; align-items: center;
  }}
  .select-tag {{
    position: absolute; left: 9px; font-size: 11px; font-weight: 700;
    color: var(--accent); pointer-events: none;
  }}
  select, button {{
    background: var(--panel-elev); color: var(--text); border: 1px solid #334155;
    border-radius: 8px; font-size: 13px; cursor: pointer;
    outline: none; transition: border-color 0.15s, background 0.15s;
    font-family: inherit;
  }}
  select {{
    padding: 7px 26px 7px 26px; appearance: none; -webkit-appearance: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 8px center;
  }}
  button {{
    padding: 7px 11px; display: inline-flex; align-items: center; justify-content: center;
    gap: 4px; white-space: nowrap;
  }}
  select:hover, button:hover {{ border-color: var(--accent); background-color: #26354d; }}
  button:active {{ transform: scale(0.97); }}
  .swap-btn {{ padding: 7px 10px; font-size: 14px; font-weight: 600; }}

  /* Stage */
  .stage-wrap {{
    position: relative; flex: 1; min-height: 0; overflow: hidden;
    user-select: none; -webkit-user-select: none;
    touch-action: none;
    background: radial-gradient(circle at center, #111827 0%, #070b14 100%);
    cursor: grab;
  }}
  .stage-wrap.panning {{ cursor: grabbing; }}
  .viewport {{
    position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    transform-origin: 0 0; will-change: transform;
  }}
  .img-layer {{
    position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none;
  }}
  .img-layer img {{
    display: block; width: 100%; height: 100%; object-fit: contain;
    -webkit-user-drag: none; user-drag: none;
  }}
  #leftLayer {{
    clip-path: inset(0 50% 0 0);
    -webkit-clip-path: inset(0 50% 0 0);
    will-change: clip-path;
  }}

  /* GPU-accelerated divider */
  .divider {{
    position: absolute; top: 0; bottom: 0; left: 0; width: 2px;
    background: rgba(255, 255, 255, 0.94);
    box-shadow: 0 0 10px rgba(0, 0, 0, 0.75);
    z-index: 10; will-change: transform;
    touch-action: none; pointer-events: none;
  }}
  .divider-hit {{
    position: absolute; top: 0; bottom: 0; left: -28px; width: 58px;
    cursor: ew-resize; touch-action: none; pointer-events: auto;
  }}
  .handle {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    width: 44px; height: 44px; border-radius: 50%;
    background: rgba(15, 23, 42, 0.9); border: 2px solid #ffffff;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.65);
    display: flex; align-items: center; justify-content: center;
    color: #fff; pointer-events: none;
    transition: transform 0.12s ease, background 0.12s ease;
  }}
  .divider.dragging .handle {{
    transform: translate(-50%, -50%) scale(1.1);
    background: rgba(14, 116, 144, 0.95);
  }}

  /* Floating corner badges */
  .corner-badge {{
    position: absolute; top: 12px; z-index: 12;
    padding: 5px 11px; border-radius: 8px;
    background: rgba(15, 23, 42, 0.78); backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
    border: 1px solid rgba(255, 255, 255, 0.18);
    font-size: 13px; font-weight: 700; letter-spacing: 0.3px; pointer-events: none;
  }}
  #badgeLeft {{ left: 12px; }}
  #badgeRight {{ right: 12px; }}

  /* Floating zoom pill (bottom-right) */
  .zoom-dock {{
    position: absolute; right: 12px; bottom: calc(14px + env(safe-area-inset-bottom, 0px));
    z-index: 14; display: flex; align-items: center; gap: 4px;
    padding: 4px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.84); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45);
  }}
  .zoom-dock button {{
    background: transparent; border: none; border-radius: 7px;
    min-width: 32px; height: 32px; padding: 0 8px; font-size: 14px; font-weight: 600;
  }}
  .zoom-dock button:hover {{ background: rgba(255, 255, 255, 0.12); }}
  .zoom-badge {{
    min-width: 44px; text-align: center; font-variant-numeric: tabular-nums;
    font-size: 12px; color: var(--accent); font-weight: 600;
  }}

  /* Attribution badge (bottom-left) */
  .attrib {{
    position: absolute; left: 12px; bottom: calc(14px + env(safe-area-inset-bottom, 0px));
    z-index: 12; max-width: 52%;
    padding: 4px 9px; border-radius: 6px;
    background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(255, 255, 255, 0.12);
    color: var(--muted); font-size: 11px; line-height: 1.3;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    pointer-events: none;
  }}

  /* Bottom hint */
  .hint {{
    position: absolute; bottom: calc(50px + env(safe-area-inset-bottom, 0px)); left: 50%;
    transform: translateX(-50%);
    padding: 5px 12px; border-radius: 999px;
    background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(255, 255, 255, 0.14);
    color: var(--muted); font-size: 12px; white-space: nowrap;
    pointer-events: none; z-index: 12;
    transition: opacity 0.4s ease;
  }}
  .hint.hidden {{ opacity: 0; }}

  /* Loading overlay */
  .loading-pill {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    z-index: 16; padding: 8px 16px; border-radius: 999px;
    background: rgba(15, 23, 42, 0.88); border: 1px solid rgba(56, 189, 248, 0.45);
    color: var(--text); font-size: 13px; display: none; align-items: center; gap: 8px;
    pointer-events: none;
  }}
  .loading-pill.show {{ display: inline-flex; }}
  .spinner {{
    width: 14px; height: 14px; border-radius: 50%;
    border: 2px solid rgba(56, 189, 248, 0.25); border-top-color: var(--accent);
    animation: spin 0.8s linear infinite;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

  /* Mobile compact responsive layout */
  @media (max-width: 768px) {{
    header {{
      padding: 8px 10px; gap: 6px;
      flex-direction: column; align-items: stretch;
    }}
    .title-box h1 {{ font-size: 14px; text-align: center; }}
    .title-box p {{ display: none; }}
    .controls {{ width: 100%; justify-content: center; }}
    .date-pair {{ width: 100%; display: grid; grid-template-columns: 1fr auto 1fr; gap: 6px; }}
    .select-wrap {{ width: 100%; }}
    select {{ width: 100%; font-size: 13px; padding: 6px 22px 6px 24px; }}
    .swap-btn {{ padding: 6px 10px; font-size: 13px; }}
    .corner-badge {{ top: 8px; padding: 4px 8px; font-size: 12px; border-radius: 6px; }}
    #badgeLeft {{ left: 8px; }}
    #badgeRight {{ right: 8px; }}
    .handle {{ width: 42px; height: 42px; }}
    .zoom-dock {{
      right: 10px; bottom: calc(10px + env(safe-area-inset-bottom, 0px));
      padding: 3px; gap: 2px;
    }}
    .zoom-dock button {{ min-width: 30px; height: 30px; padding: 0 6px; font-size: 13px; }}
    .zoom-badge {{ min-width: 40px; font-size: 11px; }}
    .attrib {{
      left: 8px; bottom: calc(12px + env(safe-area-inset-bottom, 0px));
      max-width: calc(100% - 175px); font-size: 10px; padding: 3px 7px;
    }}
    .hint {{
      left: 50%; transform: translateX(-50%);
      bottom: calc(52px + env(safe-area-inset-bottom, 0px));
      font-size: 11px; padding: 4px 10px;
    }}
  }}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="title-box">
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>
    <div class="controls">
      <div class="date-pair">
        <div class="select-wrap">
          <span class="select-tag">左</span>
          <select id="leftSelect" aria-label="左侧年份"></select>
        </div>
        <button id="swapBtn" class="swap-btn" title="交换左右年份" aria-label="交换左右年份">⇄</button>
        <div class="select-wrap">
          <span class="select-tag">右</span>
          <select id="rightSelect" aria-label="右侧年份"></select>
        </div>
      </div>
    </div>
  </header>

  <div class="stage-wrap" id="stage">
    <div class="viewport" id="viewport">
      <div class="img-layer" id="rightLayer"><img id="rightImg" alt="Right imagery" draggable="false" /></div>
      <div class="img-layer" id="leftLayer"><img id="leftImg" alt="Left imagery" draggable="false" /></div>
    </div>

    <div class="divider" id="divider">
      <div class="divider-hit" id="dividerHit"></div>
      <div class="handle" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="8 7 3 12 8 17"></polyline>
          <polyline points="16 7 21 12 16 17"></polyline>
        </svg>
      </div>
    </div>

    <div class="corner-badge" id="badgeLeft"></div>
    <div class="corner-badge" id="badgeRight"></div>

    <div class="zoom-dock">
      <button id="zoomOutBtn" title="缩小" aria-label="缩小">－</button>
      <span class="zoom-badge" id="zoomLabel">100%</span>
      <button id="zoomInBtn" title="放大" aria-label="放大">＋</button>
      <button id="resetBtn" title="重置视图" aria-label="重置视图">重置</button>
    </div>

    <div class="attrib" id="attrib"></div>
    <div class="hint" id="hint"></div>
    <div class="loading-pill" id="loadingPill"><span class="spinner"></span><span>正在加载影像...</span></div>
  </div>
</div>

<script>
const LAYERS = {layers_json};

const leftSelect = document.getElementById('leftSelect');
const rightSelect = document.getElementById('rightSelect');
const leftImg = document.getElementById('leftImg');
const rightImg = document.getElementById('rightImg');
const leftLayer = document.getElementById('leftLayer');
const badgeLeft = document.getElementById('badgeLeft');
const badgeRight = document.getElementById('badgeRight');
const stage = document.getElementById('stage');
const viewport = document.getElementById('viewport');
const divider = document.getElementById('divider');
const dividerHit = document.getElementById('dividerHit');
const zoomLabel = document.getElementById('zoomLabel');
const attribEl = document.getElementById('attrib');
const hint = document.getElementById('hint');
const loadingPill = document.getElementById('loadingPill');

const isTouch = window.matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;
hint.textContent = isTouch ? '拖动中线对比 · 双指缩放/平移' : '拖动中线对比 · 滚轮缩放 · 拖动平移';

let splitRatio = 0.5;
let scale = 1.0;
let tx = 0;
let ty = 0;

let stageRect = stage.getBoundingClientRect();
let rafId = null;
let hintDismissed = false;

let dividerPointerId = null;
const activePointers = new Map();
let panLastX = 0;
let panLastY = 0;
let pinchLastDist = 0;
let pinchLastMidX = 0;
let pinchLastMidY = 0;

function dismissHint() {{
  if (hintDismissed) return;
  hintDismissed = true;
  hint.classList.add('hidden');
}}

function populateSelects() {{
  const compact = window.innerWidth <= 768;
  const prevL = leftSelect.value || '0';
  const prevR = rightSelect.value || String(LAYERS.length - 1);
  leftSelect.innerHTML = '';
  rightSelect.innerHTML = '';
  LAYERS.forEach((layer, idx) => {{
    const text = compact ? layer.short : layer.label;
    leftSelect.add(new Option(text, idx));
    rightSelect.add(new Option(text, idx));
  }});
  leftSelect.value = prevL;
  rightSelect.value = prevR;
}}

let pendingLoads = 0;
function setImgWithRetry(imgEl, url) {{
  let retries = 0;
  pendingLoads++;
  loadingPill.classList.add('show');
  function done() {{
    pendingLoads = Math.max(0, pendingLoads - 1);
    if (pendingLoads === 0) loadingPill.classList.remove('show');
  }}
  imgEl.onload = () => {{ imgEl.onload = null; imgEl.onerror = null; done(); }};
  imgEl.onerror = () => {{
    if (retries < 2 && !url.startsWith('data:')) {{
      retries++;
      setTimeout(() => {{ imgEl.src = url + (url.includes('?') ? '&' : '?') + 'r=' + retries; }}, 600 * retries);
    }} else {{
      imgEl.onload = null; imgEl.onerror = null; done();
    }}
  }};
  imgEl.src = url;
}}

function updateImages() {{
  const l = LAYERS[Number(leftSelect.value)];
  const r = LAYERS[Number(rightSelect.value)];
  setImgWithRetry(leftImg, l.src);
  setImgWithRetry(rightImg, r.src);
  badgeLeft.textContent = '左：' + l.short;
  badgeRight.textContent = '右：' + r.short;
  const attrs = Array.from(new Set([l.attribution, r.attribution].filter(Boolean)));
  attribEl.textContent = attrs.length ? '影像来源：' + attrs.join(' | ') : '';
}}

function renderNow() {{
  rafId = null;
  const w = stageRect.width || 1;
  const splitX = splitRatio * w;

  viewport.style.transform = `translate3d(${{tx}}px, ${{ty}}px, 0) scale(${{scale}})`;
  divider.style.transform = `translate3d(${{splitX}}px, 0, 0)`;

  const localX = (splitX - tx) / scale;
  const clipRightPct = Math.max(0, Math.min(100, (1 - localX / w) * 100));
  const clipVal = `inset(0 ${{clipRightPct.toFixed(3)}}% 0 0)`;
  leftLayer.style.clipPath = clipVal;
  leftLayer.style.webkitClipPath = clipVal;

  zoomLabel.textContent = Math.round(scale * 100) + '%';
}}

function scheduleRender() {{
  if (rafId === null) {{
    rafId = requestAnimationFrame(renderNow);
  }}
}}

function clampPan() {{
  if (scale <= 1.001) {{
    scale = 1.0; tx = 0; ty = 0;
    return;
  }}
  const w = stageRect.width;
  const h = stageRect.height;
  const minTx = w - w * scale;
  const minTy = h - h * scale;
  tx = Math.min(0, Math.max(minTx, tx));
  ty = Math.min(0, Math.max(minTy, ty));
}}

function resetView() {{
  scale = 1.0;
  tx = 0;
  ty = 0;
  splitRatio = 0.5;
  stageRect = stage.getBoundingClientRect();
  scheduleRender();
}}

function zoomAt(factor, clientX, clientY) {{
  const mx = clientX - stageRect.left;
  const my = clientY - stageRect.top;
  const newScale = Math.max(1.0, Math.min(12.0, scale * factor));
  const actualFactor = newScale / scale;
  tx = mx - (mx - tx) * actualFactor;
  ty = my - (my - ty) * actualFactor;
  scale = newScale;
  clampPan();
  scheduleRender();
}}

leftSelect.addEventListener('change', updateImages);
rightSelect.addEventListener('change', updateImages);
document.getElementById('swapBtn').addEventListener('click', () => {{
  const tmp = leftSelect.value;
  leftSelect.value = rightSelect.value;
  rightSelect.value = tmp;
  updateImages();
}});
document.getElementById('zoomInBtn').addEventListener('click', () => {{
  stageRect = stage.getBoundingClientRect();
  zoomAt(1.35, stageRect.left + stageRect.width / 2, stageRect.top + stageRect.height / 2);
}});
document.getElementById('zoomOutBtn').addEventListener('click', () => {{
  stageRect = stage.getBoundingClientRect();
  zoomAt(1 / 1.35, stageRect.left + stageRect.width / 2, stageRect.top + stageRect.height / 2);
}});
document.getElementById('resetBtn').addEventListener('click', resetView);

// Smooth GPU-driven divider drag (mouse + touch)
dividerHit.addEventListener('pointerdown', (e) => {{
  e.preventDefault();
  e.stopPropagation();
  dismissHint();
  stageRect = stage.getBoundingClientRect();
  dividerPointerId = e.pointerId;
  divider.classList.add('dragging');
  dividerHit.setPointerCapture(e.pointerId);
  splitRatio = Math.max(0.02, Math.min(0.98, (e.clientX - stageRect.left) / stageRect.width));
  scheduleRender();
}});
dividerHit.addEventListener('pointermove', (e) => {{
  if (e.pointerId !== dividerPointerId) return;
  e.preventDefault();
  splitRatio = Math.max(0.02, Math.min(0.98, (e.clientX - stageRect.left) / stageRect.width));
  scheduleRender();
}});
function endDividerDrag(e) {{
  if (e.pointerId !== dividerPointerId) return;
  dividerPointerId = null;
  divider.classList.remove('dragging');
}}
dividerHit.addEventListener('pointerup', endDividerDrag);
dividerHit.addEventListener('pointercancel', endDividerDrag);

// Block native mobile browser swipe-back / bounce scrolling inside stage
stage.addEventListener('touchstart', (e) => {{
  if (e.target.closest('.zoom-dock')) return;
  e.preventDefault();
}}, {{ passive: false }});
stage.addEventListener('touchmove', (e) => {{
  if (e.target.closest('.zoom-dock')) return;
  e.preventDefault();
}}, {{ passive: false }});

// Stage: at 100% zoom, dragging anywhere slides the curtain; when zoomed in, pans map; 2 fingers pinch-zoom
let stageDraggingCurtain = false;

stage.addEventListener('pointerdown', (e) => {{
  if (dividerPointerId !== null) return;
  if (e.target.closest('.zoom-dock')) return;
  e.preventDefault();
  dismissHint();
  stageRect = stage.getBoundingClientRect();
  activePointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});
  stage.setPointerCapture(e.pointerId);

  if (activePointers.size === 1) {{
    panLastX = e.clientX;
    panLastY = e.clientY;
    if (scale > 1.01) {{
      stageDraggingCurtain = false;
      stage.classList.add('panning');
    }} else {{
      // At 100% zoom, single-finger drag anywhere smoothly moves the curtain
      stageDraggingCurtain = true;
      divider.classList.add('dragging');
      splitRatio = Math.max(0.02, Math.min(0.98, (e.clientX - stageRect.left) / stageRect.width));
      scheduleRender();
    }}
  }} else if (activePointers.size === 2) {{
    stageDraggingCurtain = false;
    divider.classList.remove('dragging');
    stage.classList.remove('panning');
    const pts = Array.from(activePointers.values());
    pinchLastDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
    pinchLastMidX = (pts[0].x + pts[1].x) / 2;
    pinchLastMidY = (pts[0].y + pts[1].y) / 2;
  }}
}});

stage.addEventListener('pointermove', (e) => {{
  if (!activePointers.has(e.pointerId)) return;
  e.preventDefault();
  activePointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});

  if (activePointers.size === 1) {{
    if (stageDraggingCurtain) {{
      splitRatio = Math.max(0.02, Math.min(0.98, (e.clientX - stageRect.left) / stageRect.width));
      scheduleRender();
    }} else if (scale > 1.01) {{
      tx += e.clientX - panLastX;
      ty += e.clientY - panLastY;
      clampPan();
      scheduleRender();
    }}
    panLastX = e.clientX;
    panLastY = e.clientY;
  }} else if (activePointers.size === 2) {{
    const pts = Array.from(activePointers.values());
    const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
    const midX = (pts[0].x + pts[1].x) / 2;
    const midY = (pts[0].y + pts[1].y) / 2;

    tx += midX - pinchLastMidX;
    ty += midY - pinchLastMidY;
    zoomAt(dist / pinchLastDist, midX, midY);

    pinchLastDist = dist;
    pinchLastMidX = midX;
    pinchLastMidY = midY;
  }}
}});

function endStagePointer(e) {{
  activePointers.delete(e.pointerId);
  if (activePointers.size === 1) {{
    const remaining = Array.from(activePointers.values())[0];
    panLastX = remaining.x;
    panLastY = remaining.y;
  }} else if (activePointers.size === 0) {{
    stageDraggingCurtain = false;
    divider.classList.remove('dragging');
    stage.classList.remove('panning');
  }}
}}
stage.addEventListener('pointerup', endStagePointer);
stage.addEventListener('pointercancel', endStagePointer);

stage.addEventListener('wheel', (e) => {{
  e.preventDefault();
  dismissHint();
  stageRect = stage.getBoundingClientRect();
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  zoomAt(factor, e.clientX, e.clientY);
}}, {{ passive: false }});

let resizeTimer = null;
window.addEventListener('resize', () => {{
  stageRect = stage.getBoundingClientRect();
  clampPan();
  scheduleRender();
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(populateSelects, 150);
}});

populateSelects();
updateImages();
stageRect = stage.getBoundingClientRect();
renderNow();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    logger.info("已生成 %s (%.2f MB)", out_path, out_path.stat().st_size / 1e6)


# ---------------------------------------------------------------------------
# 3. Timelapse MP4 & GIF with Crossfade + Timeline Progress Bar
# ---------------------------------------------------------------------------
def draw_frame_overlay(
    frame_rgb: np.ndarray,
    label: str,
    progress: float,
    all_labels: list[str],
    title_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tick_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> np.ndarray:
    h, w, _ = frame_rgb.shape
    base = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left large date badge
    pad_x = max(14, int(w * 0.015))
    pad_y = max(8, int(h * 0.012))
    margin = max(18, int(w * 0.02))
    bbox = draw.textbbox((0, 0), label, font=title_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    box_coords = [margin, margin, margin + tw + 2 * pad_x, margin + th + 2 * pad_y]
    draw.rounded_rectangle(box_coords, radius=max(8, int(w * 0.008)), fill=(10, 18, 32, 200), outline=(255, 255, 255, 90), width=2)
    draw.text((margin + pad_x, margin + pad_y - bbox[1]), label, font=title_font, fill=(255, 255, 255, 255))

    # Bottom translucent timeline bar
    bar_bg_h = max(44, int(h * 0.075))
    draw.rectangle([0, h - bar_bg_h, w, h], fill=(10, 18, 32, 185))

    track_margin = max(36, int(w * 0.04))
    track_y = h - int(bar_bg_h * 0.62)
    track_h = max(5, int(h * 0.006))
    track_w = w - 2 * track_margin

    # Track background
    draw.rounded_rectangle(
        [track_margin, track_y, track_margin + track_w, track_y + track_h],
        radius=track_h // 2,
        fill=(148, 163, 184, 90),
    )
    # Active progress fill
    fill_w = max(track_h, int(round(track_w * max(0.0, min(1.0, progress)))))
    draw.rounded_rectangle(
        [track_margin, track_y, track_margin + fill_w, track_y + track_h],
        radius=track_h // 2,
        fill=(56, 189, 248, 245),
    )

    # Year ticks along timeline
    n = len(all_labels)
    dot_r = max(4, int(h * 0.0055))
    for i, lbl in enumerate(all_labels):
        frac = i / max(1, n - 1)
        cx = int(round(track_margin + frac * track_w))
        cy = track_y + track_h // 2
        active = progress + 1e-6 >= frac
        fill_c = (56, 189, 248, 255) if active else (203, 213, 225, 170)
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=fill_c, outline=(15, 23, 42, 220), width=1)
        tb = draw.textbbox((0, 0), lbl, font=tick_font)
        ltw = tb[2] - tb[0]
        draw.text((cx - ltw // 2, cy + dot_r + 3), lbl, font=tick_font, fill=(241, 245, 249, 235) if active else (148, 163, 184, 210))

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(composed)


def render_timelapse_frames(
    items: list[dict[str, Any]],
    target_w: int,
    fps: int,
    hold_sec: float,
    fade_sec: float,
) -> list[np.ndarray]:
    orig_w, orig_h = items[0]["image"].size
    # Ensure even width & height for H.264 yuv420p
    w = target_w - (target_w % 2)
    h = int(round(orig_h * w / orig_w))
    h = h - (h % 2)

    resized_arrays = [
        np.asarray(it["image"].resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
        for it in items
    ]
    labels = [it["short_label"] for it in items]

    title_font = load_pil_font(size=max(22, int(w * 0.032)), bold=True)
    tick_font = load_pil_font(size=max(11, int(w * 0.011)), bold=False)

    hold_frames = max(1, int(round(hold_sec * fps)))
    fade_frames = max(1, int(round(fade_sec * fps)))
    n = len(items)

    frames: list[np.ndarray] = []
    for i in range(n):
        base_prog = i / max(1, n - 1)
        # Hold phase
        for _ in range(hold_frames):
            frame_u8 = np.clip(resized_arrays[i], 0, 255).astype(np.uint8)
            frames.append(draw_frame_overlay(frame_u8, labels[i], base_prog, labels, title_font, tick_font))

        # Crossfade to next image
        if i < n - 1:
            next_prog = (i + 1) / max(1, n - 1)
            for f in range(1, fade_frames + 1):
                alpha = f / (fade_frames + 1)
                blended = (1.0 - alpha) * resized_arrays[i] + alpha * resized_arrays[i + 1]
                frame_u8 = np.clip(blended, 0, 255).astype(np.uint8)
                cur_label = labels[i] if alpha < 0.5 else labels[i + 1]
                cur_prog = base_prog + alpha * (next_prog - base_prog)
                frames.append(draw_frame_overlay(frame_u8, cur_label, cur_prog, labels, title_font, tick_font))

    return frames


def build_timelapse(items: list[dict[str, Any]], cfg: dict[str, Any], mp4_path: Path, gif_path: Path) -> None:
    out_cfg = cfg["outputs"]
    hold_sec = float(out_cfg.get("hold_seconds", 1.5))
    fade_sec = float(out_cfg.get("fade_seconds", 0.5))

    # MP4
    mp4_w = int(out_cfg.get("video_width", 1920))
    mp4_fps = int(out_cfg.get("video_fps", 24))
    logger.info("正在渲染 MP4 视频 (%dpx 宽, %d fps)...", mp4_w, mp4_fps)
    mp4_frames = render_timelapse_frames(items, target_w=mp4_w, fps=mp4_fps, hold_sec=hold_sec, fade_sec=fade_sec)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        mp4_path,
        fps=mp4_fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for fr in mp4_frames:
            writer.append_data(fr)
    logger.info("已生成 %s (%.2f MB, 共 %d 帧)", mp4_path, mp4_path.stat().st_size / 1e6, len(mp4_frames))

    # GIF
    gif_w = int(out_cfg.get("gif_width", 800))
    gif_fps = int(out_cfg.get("gif_fps", 12))
    logger.info("正在渲染 GIF 动图 (%dpx 宽, %d fps)...", gif_w, gif_fps)
    gif_frames = render_timelapse_frames(items, target_w=gif_w, fps=gif_fps, hold_sec=hold_sec, fade_sec=fade_sec)
    pil_frames = [Image.fromarray(fr).quantize(colors=256, method=Image.Quantize.MEDIANCUT) for fr in gif_frames]
    duration_ms = int(round(1000 / gif_fps))
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    logger.info("已生成 %s (%.2f MB, 共 %d 帧)", gif_path, gif_path.stat().st_size / 1e6, len(gif_frames))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成多期遥感影像对比成品")
    parser.add_argument("--slider-only", action="store_true", help="仅重新生成交互式卷帘网页 compare_slider.html")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    cfg = json.loads((project_dir / "config.json").read_text(encoding="utf-8"))
    items = load_imagery_items(project_dir)

    out_dir = project_dir / "outputs"
    web_assets = project_dir / "assets" / "images"
    if args.slider_only:
        build_compare_slider_html(items, cfg, out_dir / "compare_slider.html", inline_base64=True)
        build_compare_slider_html(items, cfg, project_dir / "index.html", inline_base64=False, assets_dir=web_assets)
        logger.info("交互式卷帘网页（离线版 + 在线轻量版）已重新生成完毕！")
        return

    build_compare_grid(items, cfg, out_dir / "compare_grid.png")
    build_compare_slider_html(items, cfg, out_dir / "compare_slider.html", inline_base64=True)
    build_compare_slider_html(items, cfg, project_dir / "index.html", inline_base64=False, assets_dir=web_assets)
    build_timelapse(items, cfg, out_dir / "timelapse.mp4", out_dir / "timelapse.gif")
    logger.info("所有对比成品已全部生成完毕！")


if __name__ == "__main__":
    main()
