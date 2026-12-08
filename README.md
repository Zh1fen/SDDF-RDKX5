# SDDF on RDK X5

在地瓜机器人 RDK X5 上编译和运行 **SDDF-S / M / L**，支持浏览器上传图片、检测 API，以及与 DOSOD、YOLO-World 的同图对比。这是 [SDDF](https://github.com/Zh1fen/SDDF) 的部署配套仓库。训练代码和原始权重由上游项目维护。

## 两端怎么分工

| 运行位置 | 工作 | 对应目录 |
| --- | --- | --- |
| x86-64 Linux 或 Windows WSL 2 | 下载权重和校准数据，导出 ONNX，用 OpenExplorer 量化并编译 Bayes-E BIN | [recipes/](recipes/)、[ovcod-baselines/](ovcod-baselines/) |
| RDK X5 | 加载 BIN，由 BPU 执行模型，CPU 处理图像预处理、检测框解码和 NMS | [deploy/](deploy/)、[accelerated/](accelerated/) |
| RDK X5 | 提供网页和 HTTP API，浏览器可在同一张图上切换模型 | [web/](web/) |

从 WSL 传到 RDK 的主要产物是 `.bin`。RDK 使用 RDK OS 的运行时，模型转换所用的 Docker 在开发机上运行。

## 快速开始

1. 从原始 checkpoint 构建 SDDF-S 的单 BIN，或准备已有的同版本 BIN。见 [WSL 2 与 Linux 编译](docs/build.md)。
2. 在 RDK X5 上克隆此仓库，将 BIN 放入 `models/`。启动 `python3 web/server.py` 后，即可通过 SSH 转发访问网页。完整命令和 systemd 配置见 [板端部署与 API](docs/rdk.md)。
3. 可选。在同一套 OVCOD-D **87 个类别主提示词**下比较 SDDF、DOSOD 和 YOLO-World。见 [对比模型与词表](docs/baselines.md)。
4. 可选。启用 [YOLO-World 自定义提示词](docs/baselines.md#在网页启用自定义提示词)。安装板端文本编码器后，网页和 API 都可以用自定义类别检测。同图对比仍使用默认词表。

仓库包含源码和配置。模型权重、生成的 ONNX/BIN、数据集图片和厂商工具链分别从原发布渠道获取。源码沿用 SDDF 的 [GPL-3.0 许可证](LICENSE)，外部模型、数据和 SDK 适用各自的许可。
