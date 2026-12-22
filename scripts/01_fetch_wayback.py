#!/usr/bin/env python3
"""
步骤一：Esri World Imagery Wayback 自动筛选、去重、并发下载与亚像素级精确裁剪拼接。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fetch_wayback")

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


_thread_local = threading.local()
_CONFIG_TRUST_ENV = True
_TILE_TRUST_ENV = False


def get_session(trust_env: bool | None = None, pool_size: int = 16) -> requests.Session:
    use_env = _TILE_TRUST_ENV if trust_env is None else trust_env
    attr = "session_env" if use_env else "session_direct"
    session = getattr(_thread_local, attr, None)
    if session is None:
        session = requests.Session()
        session.trust_env = use_env
        session.headers.update({"User-Agent": USER_AGENT})
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        setattr(_thread_local, attr, session)
    return session


def detect_network_mode(test_url: str, label: str, timeout: int = 12) -> bool:
    """Detect whether direct connection (trust_env=False) or env proxy (trust_env=True) works for a given endpoint."""
    for trust_env in (False, True):
        s = requests.Session()
        s.trust_env = trust_env
        s.headers.update({"User-Agent": USER_AGENT})
        try:
            r = s.get(test_url, timeout=timeout, stream=True)
            r.close()
            if r.status_code < 400:
                logger.info("[%s] 网络模式检测成功: trust_env=%s (HTTP %d)", label, trust_env, r.status_code)
                return trust_env
        except requests.RequestException:
            continue
    return False


# ---------------------------------------------------------------------------
# Web Mercator (EPSG:3857) Tile Math
# ---------------------------------------------------------------------------
def lonlat_to_tile_float(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) to fractional Web Mercator tile coordinates (x, y)."""
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def build_tile_url(template: str, z: int, y: int, x: int) -> str:
    url = template.replace("http://", "https://")
    url = (
        url.replace("{level}", str(z))
        .replace("{row}", str(y))
        .replace("{col}", str(x))
        .replace("{z}", str(z))
        .replace("{y}", str(y))
        .replace("{x}", str(x))
    )
    return url


def fetch_bytes_with_retry(
    session: requests.Session,
    url: str,
    retries: int = 4,
    timeout: int = 20,
) -> bytes | None:
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200 and resp.content:
                return resp.content
            if resp.status_code in (404, 400):
                return None
            logger.debug("HTTP %s on attempt %d for %s", resp.status_code, attempt, url)
        except requests.RequestException as exc:
            logger.debug("Request error on attempt %d for %s: %s", attempt, url, exc)
        if attempt < retries:
            time.sleep(min(1.5 * (2 ** (attempt - 1)), 8.0))
    return None


# ---------------------------------------------------------------------------
# Wayback Config & Deduplication
# ---------------------------------------------------------------------------
def load_wayback_releases(session: requests.Session, config_url: str, retries: int, timeout: int) -> list[dict[str, Any]]:
    logger.info("正在拉取 Esri Wayback 官方配置: %s", config_url)
    raw = fetch_bytes_with_retry(session, config_url, retries=retries, timeout=timeout)
    if not raw:
        raise RuntimeError(f"无法获取 Wayback 配置文件: {config_url}")
    data = json.loads(raw.decode("utf-8"))

    releases: list[dict[str, Any]] = []
    date_re = re.compile(r"(\d{4}-\d{2}-\d{2})")
    for release_id, info in data.items():
        title = info.get("itemTitle", "")
        url = info.get("itemURL", "")
        if not url:
            continue
        m = date_re.search(title)
        if not m:
            continue
        date_str = m.group(1)
        releases.append(
            {
                "release_id": str(release_id),
                "date": date_str,
                "year": int(date_str[:4]),
                "month": int(date_str[5:7]),
                "day": int(date_str[8:10]),
                "title": title,
                "url_template": url,
            }
        )

    releases.sort(key=lambda r: (r["date"], int(r["release_id"]) if r["release_id"].isdigit() else 0))
    logger.info("共解析到 %d 个历史 Wayback 版本（%s 至 %s）", len(releases), releases[0]["date"], releases[-1]["date"])
    return releases


def probe_release_signature(
    release: dict[str, Any],
    sample_tiles: list[tuple[int, int]],
    zoom: int,
    retries: int,
    timeout: int,
) -> tuple[dict[str, Any], str | None]:
    """Fetch center + 4 corner sample tiles and compute composite MD5 hash."""
    session = get_session()
    hashes: list[str] = []
    for tx, ty in sample_tiles:
        url = build_tile_url(release["url_template"], zoom, ty, tx)
        content = fetch_bytes_with_retry(session, url, retries=retries, timeout=timeout)
        if content is None:
            return release, None
        hashes.append(hashlib.md5(content).hexdigest())
    composite = hashlib.md5("|".join(hashes).encode("ascii")).hexdigest()
    return release, composite


def select_representative_releases(
    unique_releases: list[dict[str, Any]],
    min_dates: int = 6,
    max_dates: int = 8,
    preferred_month: int = 7,
) -> list[dict[str, Any]]:
    """
    若同一年有多个更新，优先保留最接近夏季（preferred_month=7）的一期；
    最终精选 min_dates–max_dates 个代表性时期，覆盖最早到最新。
    """
    if not unique_releases:
        return []

    def summer_distance(rel: dict[str, Any]) -> tuple[int, int]:
        # Distance in days from July 15; smaller is better
        dt = datetime(2000, rel["month"], rel["day"])
        target = datetime(2000, preferred_month, 15)
        return (abs((dt - target).days), -rel["month"])

    by_year: dict[int, list[dict[str, Any]]] = {}
    for rel in unique_releases:
        by_year.setdefault(rel["year"], []).append(rel)

    yearly_best: list[dict[str, Any]] = []
    for yr in sorted(by_year.keys()):
        candidates = by_year[yr]
        best = min(candidates, key=summer_distance)
        yearly_best.append(best)

    # If fewer unique years than min_dates, supplement from remaining unique releases
    if len(yearly_best) < min_dates and len(unique_releases) > len(yearly_best):
        chosen_ids = {r["release_id"] for r in yearly_best}
        extras = [r for r in unique_releases if r["release_id"] not in chosen_ids]
        needed = min(min_dates - len(yearly_best), len(extras))
        if needed > 0:
            idxs = np.linspace(0, len(extras) - 1, needed, dtype=int)
            for idx in sorted(set(idxs.tolist())):
                yearly_best.append(extras[idx])
            yearly_best.sort(key=lambda r: r["date"])

    # If more than max_dates, always keep earliest & latest and evenly sample middle
    if len(yearly_best) > max_dates:
        idxs = np.linspace(0, len(yearly_best) - 1, max_dates)
        picked_indices = sorted({int(round(i)) for i in idxs})
        # Ensure exact count if rounding collided
        while len(picked_indices) < max_dates:
            for cand in range(1, len(yearly_best) - 1):
                if cand not in picked_indices:
                    picked_indices.append(cand)
                    if len(picked_indices) == max_dates:
                        break
            picked_indices.sort()
        selected = [yearly_best[i] for i in picked_indices]
    else:
        selected = yearly_best

    return selected


# ---------------------------------------------------------------------------
# Full ROI Tile Download & Sub-Pixel Crop
# ---------------------------------------------------------------------------
def download_and_stitch_release(
    release: dict[str, Any],
    zoom: int,
    x_min_f: float,
    y_min_f: float,
    x_max_f: float,
    y_max_f: float,
    target_w: int,
    target_h: int,
    max_workers: int,
    retries: int,
    timeout: int,
    out_path: Path,
) -> dict[str, Any]:
    tx_min = int(math.floor(x_min_f))
    tx_max = int(math.floor(x_max_f))
    ty_min = int(math.floor(y_min_f))
    ty_max = int(math.floor(y_max_f))

    nx = tx_max - tx_min + 1
    ny = ty_max - ty_min + 1
    total_tiles = nx * ny
    coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]

    canvas = Image.new("RGB", (nx * 256, ny * 256), (20, 20, 20))
    failed_tiles: list[list[int]] = []

    def _fetch_one(coord: tuple[int, int]) -> tuple[int, int, bytes | None]:
        tx, ty = coord
        url = build_tile_url(release["url_template"], zoom, ty, tx)
        return tx, ty, fetch_bytes_with_retry(get_session(), url, retries=retries, timeout=timeout)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, c) for c in coords]
        for fut in as_completed(futures):
            tx, ty, data = fut.result()
            if data is None:
                failed_tiles.append([tx, ty])
                logger.warning("[%s] 瓦片下载失败: z=%d x=%d y=%d", release["date"], zoom, tx, ty)
                continue
            try:
                tile_img = Image.open(io.BytesIO(data)).convert("RGB")
                if tile_img.size != (256, 256):
                    tile_img = tile_img.resize((256, 256), Image.Resampling.BICUBIC)
                canvas.paste(tile_img, ((tx - tx_min) * 256, (ty - ty_min) * 256))
            except Exception as exc:
                failed_tiles.append([tx, ty])
                logger.warning("[%s] 瓦片解码失败 (%d, %d): %s", release["date"], tx, ty, exc)

    # Sub-pixel exact crop matching ROI bounds
    left = (x_min_f - tx_min) * 256.0
    top = (y_min_f - ty_min) * 256.0
    right = (x_max_f - tx_min) * 256.0
    bottom = (y_max_f - ty_min) * 256.0

    cropped = canvas.transform(
        (target_w, target_h),
        Image.Transform.EXTENT,
        (left, top, right, bottom),
        resample=Image.Resampling.BICUBIC,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(out_path, format="PNG", optimize=True)

    return {
        "date": release["date"],
        "release_id": release["release_id"],
        "title": release["title"],
        "file": out_path.name,
        "width": target_w,
        "height": target_h,
        "total_tiles": total_tiles,
        "failed_tiles": len(failed_tiles),
        "signature_md5": release.get("signature_md5", ""),
    }


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    cfg = json.loads((project_dir / "config.json").read_text(encoding="utf-8"))

    roi = cfg["roi"]
    wb = cfg["wayback"]

    min_lon = float(roi["min_lon"])
    max_lon = float(roi["max_lon"])
    min_lat = float(roi["min_lat"])
    max_lat = float(roi["max_lat"])
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0

    zoom = int(wb["zoom"])
    max_workers = int(wb["max_workers"])
    retries = int(wb["retry_times"])
    timeout = int(wb["timeout_sec"])
    min_dates = int(wb.get("min_dates", 6))
    max_dates = int(wb.get("max_dates", 8))
    preferred_month = int(wb.get("preferred_month", 7))

    # Compute ROI fractional tile bounds
    x_min_f, y_min_f = lonlat_to_tile_float(min_lon, max_lat, zoom)
    x_max_f, y_max_f = lonlat_to_tile_float(max_lon, min_lat, zoom)
    cx_f, cy_f = lonlat_to_tile_float(center_lon, center_lat, zoom)

    target_w = int(round((x_max_f - x_min_f) * 256.0))
    target_h = int(round((y_max_f - y_min_f) * 256.0))
    ground_res_m = 156543.03392 * math.cos(math.radians(center_lat)) / (2.0 ** zoom)

    tx_min, ty_min = int(math.floor(x_min_f)), int(math.floor(y_min_f))
    tx_max, ty_max = int(math.floor(x_max_f)), int(math.floor(y_max_f))
    cx, cy = int(math.floor(cx_f)), int(math.floor(cy_f))

    # Sample 5 points: center + 4 corners
    sample_tiles = sorted(
        {
            (cx, cy),
            (tx_min, ty_min),
            (tx_max, ty_min),
            (tx_min, ty_max),
            (tx_max, ty_max),
        }
    )

    logger.info(
        "ROI: lon [%.4f, %.4f], lat [%.4f, %.4f] | z=%d | 瓦片网格: %d×%d | 目标尺寸: %d×%d px (≈%.2f m/px)",
        min_lon,
        max_lon,
        min_lat,
        max_lat,
        zoom,
        tx_max - tx_min + 1,
        ty_max - ty_min + 1,
        target_w,
        target_h,
        ground_res_m,
    )

    global _CONFIG_TRUST_ENV, _TILE_TRUST_ENV
    _CONFIG_TRUST_ENV = detect_network_mode(wb["config_url"], label="Wayback Config", timeout=timeout)
    config_session = get_session(trust_env=_CONFIG_TRUST_ENV, pool_size=max_workers * 2)
    all_releases = load_wayback_releases(config_session, wb["config_url"], retries=retries, timeout=timeout)

    sample_tile_url = build_tile_url(all_releases[-1]["url_template"], zoom, cy, cx)
    _TILE_TRUST_ENV = detect_network_mode(sample_tile_url, label="Wayback Tiles", timeout=timeout)

    # Probe all releases concurrently to detect actual imagery changes in Linyou
    logger.info("正在抽样对比 %d 个历史版本的中心与四角瓦片哈希（共 %d 个采样点/期）...", len(all_releases), len(sample_tiles))
    probed: list[tuple[dict[str, Any], str | None]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(probe_release_signature, rel, sample_tiles, zoom, retries, timeout)
            for rel in all_releases
        ]
        done_count = 0
        for fut in as_completed(futs):
            probed.append(fut.result())
            done_count += 1
            if done_count % 30 == 0 or done_count == len(all_releases):
                logger.info("哈希去重扫描进度: %d/%d", done_count, len(all_releases))

    # Re-sort chronologically
    probed.sort(key=lambda item: (item[0]["date"], int(item[0]["release_id"]) if item[0]["release_id"].isdigit() else 0))

    seen_hashes: set[str] = set()
    unique_releases: list[dict[str, Any]] = []
    for rel, sig in probed:
        if sig is None:
            continue
        if sig not in seen_hashes:
            seen_hashes.add(sig)
            rel_copy = dict(rel)
            rel_copy["signature_md5"] = sig
            unique_releases.append(rel_copy)

    logger.info("在麟游县研究区共检测到 %d 个实际发生更新的不重复历史版本:", len(unique_releases))
    for r in unique_releases:
        logger.info("  - %s (release_id=%s, md5=%s)", r["date"], r["release_id"], r["signature_md5"][:10])

    selected = select_representative_releases(
        unique_releases,
        min_dates=min_dates,
        max_dates=max_dates,
        preferred_month=preferred_month,
    )
    logger.info("最终精选 %d 个代表性时期进行全区拼接:", len(selected))
    for r in selected:
        logger.info("  ★ %s (release_id=%s)", r["date"], r["release_id"])

    out_dir = project_dir / "data" / "wayback_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clean old PNGs not in current selection so re-runs stay consistent
    selected_filenames = {f"{r['date']}.png" for r in selected}
    for old_png in out_dir.glob("*.png"):
        if old_png.name not in selected_filenames:
            old_png.unlink()

    downloaded_records: list[dict[str, Any]] = []
    for idx, rel in enumerate(selected, start=1):
        out_path = out_dir / f"{rel['date']}.png"
        logger.info("[%d/%d] 正在下载并拼接 %s ...", idx, len(selected), rel["date"])
        rec = download_and_stitch_release(
            release=rel,
            zoom=zoom,
            x_min_f=x_min_f,
            y_min_f=y_min_f,
            x_max_f=x_max_f,
            y_max_f=y_max_f,
            target_w=target_w,
            target_h=target_h,
            max_workers=max_workers,
            retries=retries,
            timeout=timeout,
            out_path=out_path,
        )
        downloaded_records.append(rec)
        logger.info(
            "  完成 %s -> %s (%d×%d px, 失败瓦片: %d/%d)",
            rel["date"],
            out_path.name,
            rec["width"],
            rec["height"],
            rec["failed_tiles"],
            rec["total_tiles"],
        )

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "roi": roi,
        "zoom": zoom,
        "target_width_px": target_w,
        "target_height_px": target_h,
        "ground_resolution_m_per_px": round(ground_res_m, 3),
        "all_unique_dates_detected": [
            {"date": r["date"], "release_id": r["release_id"], "signature_md5": r["signature_md5"]}
            for r in unique_releases
        ],
        "selected_releases": downloaded_records,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("元数据已保存至 %s", meta_path)


if __name__ == "__main__":
    main()
