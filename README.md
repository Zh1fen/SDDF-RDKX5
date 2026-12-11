# SDDF on RDK X5

在 RDK X5 上用 SDDF-S、M、L 检测伪装目标。可以打开网页上传图片，也可以调用 HTTP API。模型训练和原始权重见 [SDDF 主仓库](https://github.com/Zh1fen/SDDF)。

- 想先跑起来，直接 [下载预编译发布包](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest/download/sddf-rdkx5-release.zip)。里面有九个 BIN 和五张试用图。[上板部署指南](docs/deploy.md#用现成的-bin-跑起来)
- 已有 `.pth)，从 [编译自己的模型](docs/deploy.md#把训练好的-pth-编译成-bin) 开始。
- 想测精度和速度，见 [AP 和 FPS 评测指南](docs/benchmark.md)。

## RDK X5 量化部署实测

下表是本仓库默认混合精度配方的实测结果。S、M、L 共用 48 张校准图，校准分位数为 99.995%。

| 模型 | FP32 AP（.pth） | 混合精度 AP | Δ AP（点） | 1 worker FPS | 8 workers FPS | BIN (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SDDF-S | 48.64 | 46.21 | -2.43 | 21.63 | 23.05 | 15.20 |
| SDDF-M | 54.61 | 50.76 | -3.85 | 15.31 | 16.01 | 29.45 |
| SDDF-L | 57.33 | 56.25 | -1.07 | 10.58 | 10.91 | 46.76 |

- **精度**在 OVCOD-D 全量测试集的 4,354 张图、87 个类别上使用 LVIS bbox AP 评估。FP32 基线由原始 `.pth` 在 PyTorch 中运行。Δ AP 以未四舍五入的数值计算。
- **FPS** 使用 RDK X5 上的 `hrt_model_exec perf` 测量同一个 BIN 的运行时吞吐，输入为同一张 640×640 NV12 图。每种 worker 设置测两轮，每轮 200 帧。端到端应用耗时还包括图像预处理和后处理。

[完整评测报告（HTML）](docs/evaluation.html) 包含各量化档的精度与延迟、逐类 AP、模型大小、DOSOD 和 YOLO-World-v2 的 FPS 对比，以及测试条件和产物校验值。下载 HTML 后用浏览器打开，可导出 CSV 和 JSON。

## 参考资料

- [九个 BIN 的文件名和来源](docs/release.md)
- [网页 API 与常驻服务](docs/rdk.md)
- [DOSOD、YOLO-World 和常规 YOLO 对比](docs/baselines.md)
- [开发时的评测脚本和量化配置](reference/README.md)

仓库代码沿用 SDDF 的 [GPL-3.0 许可证](LICENSE)。
