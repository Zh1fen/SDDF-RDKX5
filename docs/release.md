# RDK X5 发布包

[项目首页](../README.zh-CN.md) &nbsp; / &nbsp; [部署指南](deploy.md)

| 量化档 | 文件命名 | API 的 `model` 参数 |
| --- | --- | --- |
| 混合精度 | `models/sddf-<s/m/l>-sf-glu-bpu.bin` | `s`、`m`、`l` |
| INT8 | `models/sddf-<s/m/l>-int8.bin` | `s-int8`、`m-int8`、`l-int8` |
| INT16 优先 | `models/sddf-<s/m/l>-int16.bin` | `s-int16`、`m-int16`、`l-int16` |

模型固定使用 OVCOD-D 的 87 个类别，类别顺序在 [web/labels.json](../web/labels.json)。输入是 640×640 NV12，网页和 API 会读取普通图片并完成转换。量化档名称沿用 [HTML 评测报告](evaluation.html) 的口径。

`models/SHA256SUMS` 和 `models/metrics.csv` 随发布 ZIP 提供。后者列出各 BIN 对应的 AP、1/8 worker FPS、大小和 SHA-256。按 [评测指南](benchmark.md) 测全量 AP 时，脚本会从 [ModelScope 的 OVCOD-D](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/summary) 准备原始数据。

每个尺寸共用一份改写后的 ONNX，三种精度均为 1 个 BPU 子图、0 个 CPU 节点。下载后用浏览器打开[逐层对比报告](quantization.html)，切换 S、M、L 查看各层的余弦相似度和位宽。

## 网页示例

网页自带 5 张图片和 4 段视频。选好模型后，点击缩略图就能在 RDK X5 上运行检测。

| 类型 | 示例 | 文件位置 |
| --- | --- | --- |
| 图片 | 猫头鹰、蝴蝶、猫、蜥蜴、海马 | `web/sample.jpg`、`web/samples/` |
| 视频 | 巢中的夜鹰、草坡上的杓鹬、碎石中的蝗虫、静栖的夜鹰 | `web/clips/` |
