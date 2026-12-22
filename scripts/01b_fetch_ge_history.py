#!/usr/bin/env python3
"""Linyou Google Earth historical imagery acquisition and registration.

Requires project dependencies, opencv-python-headless and GEHistoricalImagery
v0.7.1 (https://github.com/Mbucari/GEHistoricalImagery/releases/tag/v0.7.1).
Set GEHI to the CLI path if it is not in .venv/gehi/cli or PATH.
Use --help for scan, download and Google Earth Pro export options.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
wb = importlib.import_module("01_fetch_wayback")
CFG = json.loads((ROOT / "config.json").read_text())
ROI = CFG["roi"]
WEST, SOUTH, EAST, NORTH = (
    ROI[k] for k in ("min_lon", "min_lat", "max_lon", "max_lat")
)
Z = CFG["wayback"]["zoom"]
X0, Y0 = wb.lonlat_to_tile_float(WEST, NORTH, Z)
X1, Y1 = wb.lonlat_to_tile_float(EAST, SOUTH, Z)
W, H = round((X1 - X0) * 256), round((Y1 - Y0) * 256)
REF = ROOT / "data/wayback_raw/2020-09-02.png"
OUT = ROOT / "data/manual_gep"
WORK = OUT / "qa"
CACHE = ROOT / ".venv/gehi/work"
DB = "https://khmdb.google.com/dbRoot.v5?db=tm&hl=en&gl=us&output=proto"
CLI = (
    os.getenv("GEHI")
    or shutil.which("GEHistoricalImagery")
    or str(ROOT / ".venv/gehi/cli/GEHistoricalImagery")
)
WINDOWS = [
    (2002, 2007),
    (2010, 2011),
    (2013, 2014),
    (2016, 2017),
    (2018, 2018),
    (2020, 2020),
    (2022, 2023),
    (2024, 2024),
]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def network():
    env = os.environ.copy()
    env["GEHistoricalImagery_Cache"] = str(ROOT / ".venv/gehi/cache")
    for mode in (False, True):
        with requests.Session() as session:
            session.trust_env = mode
            try:
                res = session.get(DB, timeout=9)
                if res.status_code != 200 or not res.content.startswith(b"\x08\x00"):
                    continue
            except requests.RequestException:
                continue
            print(f"Google Earth dbRoot OK, trust_env={mode}", flush=True)
            if mode:
                for scheme, proxy in requests.utils.get_environ_proxies(DB).items():
                    if scheme in ("http", "https", "all"):
                        env[scheme.upper() + "_PROXY"] = proxy
            else:
                env["NO_PROXY"] = env["no_proxy"] = "*"
            return env
    raise RuntimeError("Google Earth dbRoot unavailable in both network modes")


def bounds(z):
    return tuple(math.floor((v + 180) / 360 * 2**z) for v in (WEST, SOUTH, EAST, NORTH))


def run_gehi(env, action, z, *args):
    cmd = [
        CLI,
        action,
        "--provider",
        "TM",
        "-z",
        str(z),
        "-p",
        "5",
        "--lower-left",
        f"{SOUTH},{WEST}",
        "--upper-right",
        f"{NORTH},{EAST}",
        *args,
    ]
    result = subprocess.run(
        cmd,
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=420,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-1200:])
    return result.stdout


def scan(env, z):
    raw = run_gehi(env, "availability", z, "-q", "-o", "-")
    features = json.loads(raw)
    write_json(WORK / f"availability-{z}.geojson", features)
    dates = {}
    for feature in features["features"]:
        p = feature["properties"]
        if p["provider"] != "TM" or p["zoom_level"] != z:
            raise ValueError("Unexpected availability data")
        dates[p["image_date"]] = bool(p["iscomplete"])
    print(f"z={z} complete:", [d for d, full in dates.items() if full])
    print(f"z={z} partial:", [d for d, full in dates.items() if not full])
    return dates


def tiles(day, z, env=None):
    lo, bot, hi, top = bounds(z)
    folder = CACHE / f"{z}-{day}"
    files = {
        (x, y): folder / f"{day}_{x}_{y}.jpg"
        for x in range(lo, hi + 1)
        for y in range(bot, top + 1)
    }
    for attempt in range(4):
        missing = [p for p in files.values() if not p.exists()]
        if not missing:
            break
        if env is None or attempt == 3:
            raise ValueError(f"{day}: {len(missing)} missing tiles")
        print(f"{day}: requesting exact date, {len(missing)} missing", flush=True)
        run_gehi(
            env,
            "dump",
            z,
            "-d",
            day.replace("-", "/"),
            "--date-match",
            "Exact",
            "-f",
            "{D}_{C}_{R}.jpg",
            "-o",
            str(folder),
        )
    canvas = np.empty(((top - bot + 1) * 256, (hi - lo + 1) * 256, 3), np.uint8)
    for (x, y), path in files.items():
        with Image.open(path) as im:
            if im.size != (256, 256) or im.mode != "RGB":
                raise ValueError(f"Invalid tile {path}")
            arr = np.asarray(im)
            if arr.std() < 1:
                raise ValueError(f"Blank tile {path}")
            i, j = (top - y) * 256, (x - lo) * 256
            canvas[i : i + 256, j : j + 256] = arr
    return canvas, len(files)


def project(canvas, z, pad=8):
    """Sample native EPSG:4326 at z15 Mercator pixel centers, then Wayback EXTENT.

    Keep a small real-image collar for residual registration. The extra rows and
    columns extend the same fractional sampling grid beyond the requested ROI.
    """
    lo, _, _, top = bounds(z)
    scale = 2 ** (z - Z)
    dx, dy = (X1 - X0) * 256 / W, (Y1 - Y0) * 256 / H
    left = X0 * 256 - pad * dx
    right = X1 * 256 + pad * dx
    upper = Y0 * 256 - pad * dy
    lower = Y1 * 256 + pad * dy
    ox, oy = math.floor(left) - 2, math.floor(upper) - 2
    xs = (np.arange(ox, math.ceil(right) + 2) + 0.5) * scale - lo * 256 - 0.5
    my = (np.arange(oy, math.ceil(lower) + 2) + 0.5) / (2**Z * 256)
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * my))))
    ys = (top + 1 - (lat + 180) / 360 * 2**z) * 256 - 0.5
    if (
        min(xs.min(), ys.min(), canvas.shape[1] - xs.max(), canvas.shape[0] - ys.max())
        < 1
    ):
        raise ValueError("Insufficient source margin")
    if scale > 1:
        canvas = cv2.GaussianBlur(canvas, (5, 5), 0.75, sigmaY=0.6)
    grid = np.meshgrid(xs.astype("f"), ys.astype("f"))
    merc = cv2.remap(canvas, *grid, interpolation=cv2.INTER_CUBIC)
    cropped = Image.fromarray(merc).transform(
        (W + 2 * pad, H + 2 * pad),
        Image.Transform.EXTENT,
        (left - ox, upper - oy, right - ox, lower - oy),
        resample=Image.Resampling.BICUBIC,
    )
    return np.asarray(cropped)


def features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2, tileGridSize=(24, 18)).apply(gray)
    kp, desc = cv2.SIFT_create(
        nfeatures=26000, contrastThreshold=0.015
    ).detectAndCompute(gray, None)
    if desc is None or len(kp) < 40:
        raise ValueError("Insufficient image texture")
    return np.float32([k.pt for k in kp]), np.sqrt(
        desc / (desc.sum(axis=1, keepdims=True) + 1e-8)
    )


def matches(rgb, ref):
    cv2.setRNGSeed(47)
    pts, desc = features(rgb)
    target, reference = ref
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 80})
    forward = matcher.knnMatch(desc, reference, k=2)
    good = [m for m, n in forward if m.distance < 0.74 * n.distance]
    if len(good) < 40:
        raise ValueError(f"Too few matches: {len(good)}")
    backward = matcher.match(reference[[m.trainIdx for m in good]], desc)
    # Each physical point can have multiple dominant orientations.
    seen = set()
    pairs = []
    for m, r in zip(good, backward):
        a, b = pts[m.queryIdx], target[m.trainIdx]
        key = tuple(np.round(b / 4))
        if r.trainIdx == m.queryIdx and key not in seen:
            pairs.append((a, b))
            seen.add(key)
    if len(pairs) < 40:
        raise ValueError(f"Too few reciprocal matches: {len(pairs)}")
    return np.float32(pairs).transpose(1, 0, 2).copy()


def check_sources(env, z):
    # Include west, middle and east of the main valley and all four corners.
    result = []
    for lat in [SOUTH + 0.0001, (SOUTH + NORTH) / 2, NORTH - 0.0001]:
        for lon in [WEST + 0.0001, (WEST + EAST) / 2, EAST - 0.0001]:
            args = [CLI, "info", "-l", f"{lat},{lon}", "-z", str(z), "-o", "-", "-q"]
            raw = subprocess.check_output(args, env=env, timeout=60)
            result.extend(json.loads(raw)["features"])
    write_json(
        WORK / f"source-{z}.geojson", {"type": "FeatureCollection", "features": result}
    )
    return [f["properties"] for f in result]


def filtered(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gray, (0, 0), 0.9) - cv2.GaussianBlur(gray, (0, 0), 4)


def valley_mask():
    # Approximate main road/valley corridors digitized on the 850 px reference preview.
    valley = np.zeros((H, W), np.uint8)
    for line in [
        [
            (0, 300),
            (100, 305),
            (213, 326),
            (330, 313),
            (466, 274),
            (558, 294),
            (650, 322),
            (735, 303),
            (850, 352),
        ],
        [
            (334, 315),
            (335, 370),
            (305, 420),
            (218, 465),
            (230, 544),
            (193, 590),
            (212, 662),
        ],
    ]:
        cv2.polylines(valley, [np.int32(np.array(line) * W / 850)], False, 1, 245)
    return valley


def peak(l, c, r):
    return 0.5 * (l - r) / (l - 2 * c + r + 1e-10)


def patches(reference, aligned, parity):
    """Nonoverlapping 80px templates. Accept by correlation, never by residual."""
    a, b = filtered(reference), filtered(aligned)
    valley = valley_mask()
    points = []
    for j, y in enumerate(range(64, H - 52, 80)):
        for i, x in enumerate(range(64, W - 52, 80)):
            if (i + j) % 2 != parity:
                continue
            patch = a[y - 40 : y + 40, x - 40 : x + 40]
            area = b[y - 52 : y + 52, x - 52 : x + 52]
            corr = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(corr)
            if score < 0.45:
                continue
            dx, dy = float(u - 12), float(v - 12)
            if 0 < u < 24:
                dx += peak(*corr[v, u - 1 : u + 2])
            if 0 < v < 24:
                dy += peak(*corr[v - 1 : v + 2, u])
            points.append((x, y, score, dx, dy, valley[y, x]))
    if len(points) < 50:
        raise ValueError(f"Too few reliable patches: {len(points)}")
    return np.array(points)


def refine(src, matrix, anchors):
    # Smooth residuals in target pixels. Compose both mappings before interpolation.
    x, y, score, dx, dy, _ = anchors.T
    if np.max(np.hypot(dx, dy)) > 6:
        raise ValueError("Large local deformation, inspect manually")
    gx = np.arange(0, W + 32, 32)
    gy = np.arange(0, H + 32, 32)
    wx = np.exp(-0.5 * ((gx[:, None] - x) / 120) ** 2) * score**2
    wy = np.exp(-0.5 * ((gy[:, None] - y) / 120) ** 2)
    denom = wy @ wx.T + 0.05
    yy, xx = np.indices((H, W), np.float32)

    def smooth(d):
        values = (wy * d) @ wx.T / denom
        return cv2.remap(values.astype("f"), xx / 32, yy / 32, cv2.INTER_LINEAR)

    xx += smooth(dx)
    yy += smooth(dy)
    inv = cv2.invertAffineTransform(matrix)
    sx, sy = [(a * xx + b * yy + c).astype("f") for a, b, c in inv]
    if (
        min(
            sx.min(), sy.min(), src.shape[1] - 1 - sx.max(), src.shape[0] - 1 - sy.max()
        )
        < 2
    ):
        raise ValueError("Registration would expose a border")
    return cv2.remap(src, sx, sy, cv2.INTER_CUBIC)


def stats(points):
    if len(points) < 10:
        raise ValueError("Insufficient checkpoints")
    errors = np.hypot(points[:, 3], points[:, 4])
    return {
        "n": len(points),
        "rmse_px": round(float(np.sqrt(np.mean(errors**2))), 4),
        "p95_px": round(float(np.percentile(errors, 95)), 4),
        "max_px": round(float(errors.max()), 4),
        "ge_2px": int(sum(errors >= 2)),
    }


def register(src, reference, ref_features, day):
    a, b = matches(src, ref_features)
    # Hold out the odd checkerboard squares in both fitting stages.
    use = (np.floor((b[:, 0] - 24) / 80) + np.floor((b[:, 1] - 24) / 80)) % 2 == 0
    matrix, inlier = cv2.estimateAffine2D(
        a[use],
        b[use],
        ransacReprojThreshold=3,
        confidence=0.999,
        maxIters=5000,
        refineIters=15,
    )
    if matrix is None or inlier.sum() < 20 or np.linalg.det(matrix[:, :2]) <= 0:
        raise ValueError(f"{day}: unreliable affine fit")
    rough = cv2.warpAffine(src, matrix, (W, H), flags=cv2.INTER_CUBIC)
    anchors = patches(reference, rough, 0)
    aligned = refine(src, matrix, anchors)
    check = patches(reference, aligned, 1)
    for label, points in [("anchors", anchors), ("check", check)]:
        np.savetxt(
            WORK / f"{day}-{label}.csv",
            points,
            fmt="%.6f",
            delimiter=",",
            header="x,y,ncc,dx_px,dy_px,valley",
            comments="",
        )
    quality = {
        "affine_src_to_reference": matrix.tolist(),
        "sift_inliers": int(inlier.sum()),
        "local_anchors": len(anchors),
        "all": stats(check),
        "valley": stats(check[check[:, 5] == 1]),
    }
    print(day, quality, flush=True)
    return Image.fromarray(aligned), quality


def choose(dates):
    eligible = [
        d
        for d, full in dates.items()
        if full and "2002" <= d < "2025" and d[:4] not in ("2008", "2019", "2021")
    ]

    def rank(day):
        return abs(int(day[5:7]) - 8), day

    selected = []
    for first, last in WINDOWS:
        group = [d for d in eligible if first <= int(d[:4]) <= last]
        if group:
            selected.append(min(group, key=rank))
    # Favor the unrepresented years in the long gap over duplicate seasons.
    if len(selected) < 6:
        for d in sorted(eligible, key=rank):
            if all(e[:4] != d[:4] for e in selected):
                selected.append(d)
            if len(selected) >= 6:
                break
    return sorted(selected[:8])


def save(day, img, record):
    if img.mode != "RGB" or img.size != (2913, 2267):
        raise ValueError("Invalid output grid")
    a = np.asarray(img)
    dark = a.max(axis=2)
    bright = float((a.min(axis=2) > 210).mean())
    if cv2.blur(dark, (20, 20)).min() < 24 or bright > 0.05:
        raise ValueError(f"{day}: suspected black block or extensive bright cover")
    qa = record["quality"]
    if qa["all"]["rmse_px"] >= 2 or qa["valley"]["ge_2px"]:
        raise ValueError(f"{day}: failed registration check")
    qa["bright_fraction_rgb_gt210"] = round(bright, 6)
    qa["checkpoints"] = f"qa/{day}-check.csv"
    qa["method"] = (
        "Held-out checkerboard blocks, 80x80 px bandpass normalized cross-correlation "
        ">=0.45, +/-12 px search, subpixel quadratic peaks. Valley is an approximate "
        "road and river corridor drawn on the Wayback reference."
    )
    meta = OUT / "metadata_gep.json"
    entries = json.loads(meta.read_text()) if meta.exists() else []
    path = OUT / f"{day}.png"
    tmp = WORK / f"{day}.tmp"
    img.save(tmp, format="PNG")
    with Image.open(tmp) as check:
        check.load()
        if check.mode != "RGB" or not np.array_equal(a, np.asarray(check)):
            raise ValueError("PNG readback failed")
    if path.exists() and path.read_bytes() != tmp.read_bytes():
        tmp.unlink()
        raise FileExistsError(f"Refusing to replace different existing image: {path}")
    tmp.replace(path)
    record.update(
        file=path.name,
        capture_date=day,
        width=W,
        height=H,
        crs="EPSG:3857",
        zoom=Z,
        roi=ROI,
        reference=str(REF.relative_to(ROOT)),
    )
    entries = [r for r in entries if r["file"] != path.name] + [record]
    write_json(meta, sorted(entries, key=lambda r: r["capture_date"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan", action="store_true", help="Only query availability and attribution"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use saved queries and cached tiles"
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="GEP export named by verified capture date. "
        "Use outputs/linyou_roi.kml, hide polygon/labels/terrain and include margins.",
    )
    parser.add_argument(
        "--inset",
        type=int,
        nargs=4,
        default=(0, 0, 0, 0),
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Exclude UI margins in source pixels",
    )
    parser.add_argument(
        "--attribution", help="Provider credits for a verified GEP export"
    )
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if (W, H, Z) != (2913, 2267, 15):
        raise ValueError("Unexpected Wayback grid")
    z = Z + 1  # oversample native geographic imagery to avoid undersampling north-south
    if args.export:
        if not args.attribution:
            parser.error("--export requires --attribution")
        day = args.export.stem
        fmt = {4: "%Y", 7: "%Y-%m", 10: "%Y-%m-%d"}.get(len(day))
        if not fmt or dt.datetime.strptime(day, fmt).strftime(fmt) != day:
            parser.error("Expected YYYY[-MM[-DD]] as export filename")
        days = [day]
    else:
        if args.offline:
            env = None
            dates = {
                f["properties"]["image_date"]: bool(f["properties"]["iscomplete"])
                for f in json.loads((WORK / f"availability-{z}.geojson").read_text())[
                    "features"
                ]
            }
            sources = [
                f["properties"]
                for f in json.loads((WORK / f"source-{z}.geojson").read_text())[
                    "features"
                ]
            ]
        else:
            env = network()
            scan(env, Z)
            dates = scan(env, z)
            sources = check_sources(env, z)
        days = choose(dates)
        print("Selected full-coverage dates:", days)
        if args.scan:
            return
        if not days:
            raise ValueError("No full-coverage historical dates")
    reference = np.asarray(Image.open(REF).convert("RGB"))
    if reference.shape != (H, W, 3):
        raise ValueError("Unexpected reference image dimensions")
    ref_features = features(reference)
    failures = []
    for day in days:
        try:
            if args.export:
                im = Image.open(args.export).convert("RGB")
                l, t, r, b = args.inset
                if min(args.inset) < 0 or im.width - l - r < W or im.height - t - b < H:
                    raise ValueError("Insufficient export area after excluding UI")
                src = np.asarray(im.crop((l, t, im.width - r, im.height - b)))
                record = {
                    "source": "Google Earth Pro Historical",
                    "attribution": args.attribution,
                    "resolution_note": f"Export {im.width}x{im.height}, native GSD unknown",
                    "alignment_method": "GEP nadir export to Wayback",
                }
            else:
                info = [
                    p
                    for p in sources
                    if p["imagery_date"] == day and p["zoom_level"] == z
                ]
                if len({(p["row"], p["column"]) for p in info}) != 9:
                    raise ValueError(
                        f"{day}: inconsistent source date at sample points"
                    )
                canvas, count = tiles(day, z, env)
                src = project(canvas, z)
                record = {
                    "source": "Google Earth Historical",
                    "attribution": "Google Earth, "
                    + ", ".join(sorted({p["tm_provider"] for p in info})),
                    "epoch_samples": sorted({p["tm_epoch"] for p in info}),
                    "capture_date_basis": "GE Time Machine tile date, Exact only, 9 info samples",
                    "availability": f"qa/availability-{z}.geojson",
                    "sources": f"qa/source-{z}.geojson",
                    "total_tiles": count,
                    "failed_tiles": 0,
                    "source_zoom": z,
                    "resolution_note": "EPSG:4326 z16 sampled onto Web Mercator z15 (~3.93 m/px at center). Native sensor GSD unknown.",
                    "alignment_method": "EPSG:4326 to EPSG:3857; Wayback bicubic EXTENT",
                }
            img, qa = register(src, reference, ref_features, day)
            record["quality"] = qa
            record["alignment_method"] += (
                " + RootSIFT/RANSAC affine + smoothed local NCC offsets (sigma 120 px)"
            )
            save(day, img, record)
        except (
            OSError,
            ValueError,
            RuntimeError,
            subprocess.SubprocessError,
            cv2.error,
        ) as error:
            print(day, error, file=sys.stderr)
            failures.append(day)
    if failures:
        raise SystemExit(f"Failed dates: {failures}")


if __name__ == "__main__":
    main()
