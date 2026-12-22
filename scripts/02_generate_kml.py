#!/usr/bin/env python3
"""
步骤二：根据 config.json 生成精确对齐的 Google Earth Pro 视角锁定 KML。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


def compute_lookat_range(min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> float:
    """Estimate Google Earth camera range (meters) to frame the full ROI cleanly."""
    center_lat = (min_lat + max_lat) / 2.0
    width_m = (max_lon - min_lon) * 111_320.0 * math.cos(math.radians(center_lat))
    height_m = (max_lat - min_lat) * 110_574.0
    # Google Earth vertical FOV is ~35-45 deg; 1.65x max span frames ROI comfortably
    return round(max(width_m, height_m) * 1.65, 1)


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    cfg = json.loads((project_dir / "config.json").read_text(encoding="utf-8"))
    roi = cfg["roi"]

    min_lon = float(roi["min_lon"])
    max_lon = float(roi["max_lon"])
    min_lat = float(roi["min_lat"])
    max_lat = float(roi["max_lat"])
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0
    cam_range = compute_lookat_range(min_lon, max_lon, min_lat, max_lat)

    roi_name = escape(roi.get("name", "麟游县研究区 ROI"))
    project_name = escape(cfg.get("project_name", "麟游县历史遥感影像对比"))

    coords = (
        f"{min_lon:.6f},{min_lat:.6f},0\n"
        f"              {max_lon:.6f},{min_lat:.6f},0\n"
        f"              {max_lon:.6f},{max_lat:.6f},0\n"
        f"              {min_lon:.6f},{max_lat:.6f},0\n"
        f"              {min_lon:.6f},{min_lat:.6f},0"
    )

    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{project_name}</name>
    <description>双击“{roi_name}”即可在 Google Earth Pro 中锁定正射视角（tilt=0, heading=0），用于补充导出 2000-2013 年早期历史影像至 data/manual_gep/ 目录。</description>
    <Style id="roiStyle">
      <LineStyle>
        <color>ff00ffff</color>
        <width>3</width>
      </LineStyle>
      <PolyStyle>
        <color>2200ffff</color>
        <fill>1</fill>
        <outline>1</outline>
      </PolyStyle>
    </Style>
    <Placemark>
      <name>{roi_name}</name>
      <description>WGS84 边界: lon [{min_lon}, {max_lon}], lat [{min_lat}, {max_lat}]</description>
      <styleUrl>#roiStyle</styleUrl>
      <LookAt>
        <longitude>{center_lon:.6f}</longitude>
        <latitude>{center_lat:.6f}</latitude>
        <altitude>0</altitude>
        <heading>0</heading>
        <tilt>0</tilt>
        <range>{cam_range:.1f}</range>
        <altitudeMode>relativeToGround</altitudeMode>
      </LookAt>
      <Polygon>
        <tessellate>1</tessellate>
        <outerBoundaryIs>
          <LinearRing>
            <coordinates>
              {coords}
            </coordinates>
          </LinearRing>
        </outerBoundaryIs>
      </Polygon>
    </Placemark>
  </Document>
</kml>
"""

    out_path = project_dir / "outputs" / "linyou_roi.kml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(kml, encoding="utf-8")
    print(f"[OK] KML 已生成: {out_path} (center=({center_lon:.4f}, {center_lat:.4f}), range={cam_range:.1f} m)")


if __name__ == "__main__":
    main()
