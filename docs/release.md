# RDK X5 发布包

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
