# RDK X5 发布包

[项目首页](../README.zh-CN.md) &nbsp; / &nbsp; [部署指南](deploy.md) · [实拍素材](#footage)

| 量化档 | 文件命名 | API 的 `model` 参数 |
| --- | --- | --- |
| 混合精度 | `models/sddf-<s/m/l>-sf-glu-bpu.bin` | `s`、`m`、`l` |
| INT8 | `models/sddf-<s/m/l>-int8.bin` | `s-int8`、`m-int8`、`l-int8` |
| INT16 优先 | `models/sddf-<s/m/l>-int16.bin` | `s-int16`、`m-int16`、`l-int16` |

模型固定使用 OVCOD-D 的 87 个类别，类别顺序在 [web/labels.json](../web/labels.json)。输入是 640×640 NV12，网页和 API 会读取普通图片并完成转换。量化档名称沿用 [HTML 评测报告](evaluation.html) 的口径。

`models/SHA256SUMS` 和 `models/metrics.csv` 随发布 ZIP 提供。后者列出各 BIN 对应的 AP、1/8 worker FPS、大小和 SHA-256。按 [评测指南](benchmark.md) 测全量 AP 时，脚本会从 [ModelScope 的 OVCOD-D](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/summary) 准备原始数据。

## 网页示例图片

源码中的五张示例取自 [OVCOD-D 的 test 划分](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/summary)，部署时会随网页复制到 RDK。

| 网页示例 | 源码路径 | 数据集原文件名 |
| --- | --- | --- |
| 猫头鹰 | `web/sample.jpg` | `COD10K-CAM-3-Flying-65-Owl-4608.jpg` |
| 蝴蝶 | `web/samples/butterfly.jpg` | `COD10K-CAM-3-Flying-55-Butterfly-3335.jpg` |
| 猫 | `web/samples/cat.jpg` | `COD10K-CAM-2-Terrestrial-23-Cat-1378.jpg` |
| 蜥蜴 | `web/samples/lizard.jpg` | `NC4K-33-Lizard-382.jpg` |
| 海马 | `web/samples/seahorse.jpg` | `NC4K-70-Sea horse-1194.jpg` |

## Footage

[SDDF on RDK X5 · 0:57](rdkx5-demo.mp4) uses four excerpts from Wikimedia Commons. The excerpts were trimmed, resized and overlaid with SDDF-S predictions. Each adapted clip retains the license shown below. The GIF previews the nest, curlew and grasshopper clips.

| Scene | Source and author | License |
| --- | --- | --- |
| Nightjar at the nest | [Marc Plomp, Natuur Digitaal · Stichting Natuurbeelden](https://commons.wikimedia.org/wiki/File:Nachtzwaluw_met_nest_met_ei_en_jongen-4961823.webm) | [CC BY-SA 3.0 NL](https://creativecommons.org/licenses/by-sa/3.0/nl/) |
| Curlew in grass | [Maoileann](https://commons.wikimedia.org/wiki/File:Curlew_Camouflage-1012650,_Dingle_Peninsula,_Co._Kerry,_Ireland.webm) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Red band-winged grasshoppers | [Wolfgang Forstmeier](https://commons.wikimedia.org/wiki/File:Oedipoda_germanica_--_Rotfl%C3%BCgelige_%C3%96dlandschrecke_--_Red_Band-winged_Grasshopper.webm) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Nightjar at rest | [Marc Plomp, Natuur Digitaal · Stichting Natuurbeelden](https://commons.wikimedia.org/wiki/File:Nachtzwaluw_op_tak_of_prikkeldraad-4961792.webm) | [CC BY-SA 3.0 NL](https://creativecommons.org/licenses/by-sa/3.0/nl/) |

The field clips show box locations. Species names in the credits identify the footage. The two still comparisons use `COD10K-CAM-3-Flying-65-Owl-4511.jpg` and `CAMO-43-Frog-343.jpg` from [OVCOD-D](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/summary).
