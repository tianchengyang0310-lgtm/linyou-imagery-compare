# 陕西省宝鸡市麟游县历史高清遥感影像对比

基于 **Esri World Imagery Wayback** 与 **Google Earth Historical（CNES / Airbus）** 多源融合、真实拍摄日期核验去重并亚像素配准（全区 RMSE < 0.65 px）的 **2008–2025 年（8 期）** 麟游县城及周边历史高清遥感影像交互式卷帘对比网页与自动化流水线。

## 在线预览（GitHub Pages）

- 交互式卷帘对比网页：https://tianchengyang0310-lgtm.github.io/linyou-imagery-compare/

## 覆盖范围（WGS84）

- 经度：`107.735°E – 107.860°E`
- 纬度：`34.635°N – 34.715°N`
- 覆盖区域：麟游县城、大湾、九成宫镇、南坊、栗川村、峡口及 S306/G342 沿线

## 收录时期（共 8 期真实独立拍摄影像）

| 真实拍摄时期 | 数据来源与卫星传感器 | 备注 |
| --- | --- | --- |
| `2008-01-15` | Esri Wayback · SPOT 5（2.5 m） | 早期中分辨率底图 |
| `2008–2014` | Esri Wayback · QB02 / GE01 / WV02（0.46–0.6 m） | 多景拼接镶嵌 |
| `2013-12-02` | Google Earth, Image © CNES / Airbus | 全区配准 RMSE 0.59 px |
| `2015-08-06` | Google Earth, Image © CNES / Airbus | 全区配准 RMSE 0.63 px |
| `2018-05-03` | Google Earth, Image © CNES / Airbus | 全区配准 RMSE 0.53 px |
| `2019-03-20` | Esri Wayback · WorldView-3（0.31 m） | 单景高清全覆盖 |
| `2021-11-09` | Esri Wayback · WorldView-2（0.5 m）+ 局部 WV03 | 县城主体更新 |
| `2025-05–09` | Esri Wayback · Maxar Legion LG02/LG04（0.34 m）+ 中心局部 WV02 | 最新高清影像 |

## 影像版权与署名说明

- Esri World Imagery Wayback 底图来源：Esri, Maxar, Earthstar Geographics, and the GIS User Community
- Google Earth 历史影像来源：Google Earth, Image © CNES / Airbus（遵循 [Google 地理产品署名规范](https://about.google/brand-resource-center/products-and-services/geo-guidelines/)）

## 本地复现

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_fetch_wayback.py
python scripts/01b_fetch_ge_history.py
python scripts/02_generate_kml.py
python scripts/03_build_outputs.py
```
