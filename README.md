# 陕西省宝鸡市麟游县历史高清遥感影像对比

基于 Esri World Imagery Wayback 自动获取、去重并亚像素对齐的 2014–2026 年麟游县城及周边历史高清遥感影像交互式卷帘对比网页与自动化流水线。

## 在线预览（GitHub Pages）

- 交互式卷帘对比网页：https://tianchengyang0310-lgtm.github.io/linyou-imagery-compare/

## 覆盖范围（WGS84）

- 经度：`107.735°E – 107.860°E`
- 纬度：`34.635°N – 34.715°N`
- 覆盖区域：麟游县城、大湾、九成宫镇、南坊、栗川村、峡口及 S306/G342 沿线

## 收录时期（8 期代表性影像）

`2014-11-12` · `2017-02-27` · `2020-09-02` · `2021-05-19` · `2023-06-29` · `2024-06-06` · `2025-04-24` · `2026-05-28`

## 本地复现

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_fetch_wayback.py
python scripts/02_generate_kml.py
python scripts/03_build_outputs.py
```
