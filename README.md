# 陕西省宝鸡市麟游县历史高清遥感影像对比

基于 Esri World Imagery Wayback 自动获取、真实拍摄日期核验去重并亚像素对齐的 **2008–2025 年**麟游县城及周边历史高清遥感影像交互式卷帘对比网页与自动化流水线。

## 在线预览（GitHub Pages）

- 交互式卷帘对比网页：https://tianchengyang0310-lgtm.github.io/linyou-imagery-compare/

## 覆盖范围（WGS84）

- 经度：`107.735°E – 107.860°E`
- 纬度：`34.635°N – 34.715°N`
- 覆盖区域：麟游县城、大湾、九成宫镇、南坊、栗川村、峡口及 S306/G342 沿线

## 收录时期（5 期真实独立拍摄影像，已通过 Esri Metadata 核验）

| 真实拍摄时期 | 卫星传感器与原始分辨率 | 对应 Wayback 版本 |
| --- | --- | --- |
| `2008-01-15` | SPOT 5（2.5 m） | `2014-11-12` |
| `2008–2014`（多景镶嵌） | QuickBird-2 / GeoEye-1 / WorldView-2（0.46–0.6 m） | `2017-02-27` |
| `2019-03-20` | WorldView-3（0.31 m） | `2020-09-02` |
| `2021-11-09` | WorldView-2（0.5 m）+ 局部 WV03 | `2023-06-29` |
| `2025-05–09` | Maxar Legion LG02/LG04（0.34 m）+ 中心局部 WV02 | `2026-05-28` |

## 本地复现

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_fetch_wayback.py
python scripts/02_generate_kml.py
python scripts/03_build_outputs.py
```
