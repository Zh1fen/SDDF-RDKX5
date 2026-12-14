# SDDF on RDK X5

[![License: GPLv3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![RDK X5 Release](https://img.shields.io/github/v/release/Zh1fen/SDDF-RDKX5?label=RDK%20X5)](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest)

[English](README.md) · **简体中文**

在 RDK X5 上用 [SDDF](https://github.com/Zh1fen/SDDF) 检测伪装目标。可以直接用九个预编译模型，也可以从自己的 `.pth` 开始，导出 ONNX、量化并上板。

**[训练到部署](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.zh-CN.md)** &nbsp; · &nbsp; [部署指南](docs/deploy.md) · [网页与 API](docs/rdk.md) · [评测方法](docs/benchmark.md) · [完整报告](docs/evaluation.html)

<p align="center">
  <a href="docs/rdkx5-demo.mp4"><img src="docs/rdkx5-demo.gif" width="608" alt="SDDF-S 在草丛和碎石中定位伪装目标"></a>
  <br>
  <a href="docs/rdkx5-demo.mp4"><strong>▶ 观看完整视频 · 0:52</strong></a> &nbsp; · &nbsp; SDDF-S · INT8 + INT16
</p>

先找找草丛里的夜鹰，再看模型给出的框。四段实拍展示目标定位，随后是两组 OVCOD-D 原图对照。画面中的 FPS 按最近 15 帧的板端推理时间计算。

## 🚀 直接用发布包在 RDK X5 推理

[下载发布 ZIP](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest/download/sddf-rdkx5-release.zip)，解压后进入包含 `recipes/` 和 `models/` 的目录。SDDF-S、M、L 各有混合精度、INT8 和 INT16 优先三档。先试 SDDF-S 混合精度即可。

开发机用 Bash、SSH 和 SCP，板子用 RDK OS 自带的 Python 和 BPU 运行时。把 `BOARD` 换成平时登录板子的地址。

```bash
BOARD=user@192.168.1.50
sha256sum -c models/SHA256SUMS
bash recipes/deploy_board.sh "$BOARD" all
ssh -t -L 8765:127.0.0.1:8765 "$BOARD" 'cd ~/sddf-rdkx5 && python3 web/server.py'
```

打开[检测网页](http://127.0.0.1:8765/)，试试五张 [OVCOD-D 样图](docs/release.md)，也可以上传自己的图片。按 `Ctrl+C` 退出服务。

**想试视频？** 拖入 MP4 或 WebM，点“开始检测”。[视频操作说明](docs/rdk.md#检测本地视频) 也可以点“实拍视频”里的夜鹰、杓鹬或蝗虫，直接用当前模型检测。

**实时检测**　从[本机入口](http://127.0.0.1:8765/)选择电脑或 RDK 摄像头，点“开启摄像头并检测”。[连接与设置](docs/rdk.md#摄像头实时检测)

## 📊 RDK X5 量化部署实测

下表是本仓库默认混合精度配方的实测结果。S、M、L 共用 48 张校准图，校准分位数为 99.995%。

| 模型 | FP32 AP（.pth） | 混合精度 AP | Δ AP（点） | 1 worker FPS | 8 workers FPS | BIN (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SDDF-S | 48.64 | 46.21 | -2.43 | 21.62 | 23.05 | 15.20 |
| SDDF-M | 54.61 | 50.76 | -3.85 | 15.30 | 16.00 | 29.45 |
| SDDF-L | 57.33 | 56.25 | -1.07 | 10.58 | 10.92 | 46.76 |

- **精度**在 OVCOD-D 全量测试集的 4,354 张图、87 个类别上使用 LVIS bbox AP 评估。FP32 基线由原始 `.pth` 在 PyTorch 中运行。Δ AP 以未四舍五入的数值计算。
- **FPS** 使用 RDK X5 上的 `hrt_model_exec perf` 测量同一个 BIN 的运行时吞吐，输入为同一张 640×640 NV12 图。每种 worker 设置测两轮，每轮 200 帧。端到端应用耗时还包括图像预处理和后处理。

[完整评测报告（HTML）](docs/evaluation.html) 包含各量化档的精度与延迟、逐类 AP、模型大小、DOSOD 和 YOLO-World-v2 的 FPS 对比，以及测试条件和产物校验值。下载 HTML 后用浏览器打开，可导出 CSV 和 JSON。 下载[逐层对比报告](docs/quantization.html)，可以按节点查看三档精度的余弦相似度和实际位宽。

## 运行前

| 在哪里 | 要准备什么 |
| --- | --- |
| 开发机 | x86-64 Linux，或 Windows 上的 WSL 2 Ubuntu。安装 Docker Engine，编译用 CPU 即可。 |
| RDK X5 | 能通过 SSH 登录，使用 RDK OS 自带的系统 Python 和 BPU 运行时。 |

Docker 只在开发机上用。首次安装或遇到镜像下载问题，见 [WSL 2 / Linux 编译指南](docs/build.md)。

## 1. 在开发机编译模型

从 SDDF 主仓库开始时，先在根目录运行 `git submodule update --init deployment/rdkx5`，再进入 `deployment/rdkx5/`。

在开发机终端进入仓库根目录（包含 `recipes/` 的目录），先准备环境。脚本拉取或复用官方 OpenExplorer X5 CPU v1.2.8 镜像，并准备固定版本的 SDDF 源码和导出依赖。

```bash
bash recipes/prepare.sh
```

按需要选择尺寸。编译脚本会从 ModelScope 下载并校验对应的权重和校准样本，然后导出 ONNX、量化并编译。

| 模型 | 编译命令 | 生成的 BIN |
| --- | --- | --- |
| SDDF-S | `bash recipes/sddf/build.sh s` | `build/sddf-s/output/sddf-s-sf-glu-bpu.bin` |
| SDDF-M | `bash recipes/sddf/build.sh m` | `build/sddf-m/output/sddf-m-sf-glu-bpu.bin` |
| SDDF-L | `bash recipes/sddf/build.sh l` | `build/sddf-l/output/sddf-l-sf-glu-bpu.bin` |

默认编译混合精度。用 `--precision int8` 或 `--precision int16` 选择单档，传 `--precision all` 一次编出三档。同一尺寸的三档共用一份 ONNX 和 48 张校准图。

```bash
bash recipes/sddf/build.sh s --precision all    # SDDF-S × 3
bash recipes/sddf/build.sh all --precision all  # SDDF-S/M/L × 3
```

每个 BIN 都只有一个 BPU 子图。输出目录旁的 `graph.json` 记录节点位宽和子图数量，`build.log` 和 `artifacts.sha256` 保存编译日志和文件校验值。INT16 优先档仍有部分运算使用 INT8。

### 用自己的训练权重编译

从 [SDDF 主仓库](https://github.com/Zh1fen/SDDF#training-and-evaluation) 训练得到的 `work_dirs/` 中挑选一份 `.pth`，复制到开发机。下面以 SDDF-S 为例。

```bash
bash recipes/sddf/build.sh s ~/weights/my-sddf-s.pth
```

SDDF-M 和 SDDF-L 分别使用对应尺寸的权重，把 `s` 换成 `m` 或 `l`。编译会使用 OVCOD-D 训练集的 48 张图做校准。[训练权重编译指南](docs/deploy.md#把训练好的-pth-编译成-bin)

### 编译后测全量 AP 和 FPS

在开发机运行下面的命令。把 `user@rdk-host` 换成板子的 SSH 地址，最后一个参数填已编译的尺寸 `s`、`m` 或 `l`。

```bash
bash recipes/sddf/evaluate.sh user@rdk-host s
```

脚本准备全量 OVCOD-D 测试图，把 BIN 发到 RDK 跑检测和 1/8 worker 测速，再回收预测并在开发机计算 AP。结果写入 `results/evaluation/<尺寸>/run-*/metrics.json`。首次评测的数据准备和单独测速见 [评测指南](docs/benchmark.md)。

使用发布包时，先运行 `bash recipes/prepare.sh` 准备评测环境。要评测某个指定档位，在命令末尾加上 BIN 路径，例如：

```bash
bash recipes/sddf/evaluate.sh user@rdk-host s models/sddf-s-int8.bin
```

## 2. 从开发机部署到 RDK

把 `user@rdk-host` 替换为你的 RDK 用户名和 IP 地址。在开发机的仓库根目录运行部署脚本，最后一个参数填已编译的尺寸 `s`、`m` 或 `l`。下面以 SDDF-S 为例。

```bash
bash recipes/deploy_board.sh user@rdk-host s
```

如果已经编译了三个尺寸，可以依次部署。

```bash
bash recipes/deploy_board.sh user@rdk-host s &&
bash recipes/deploy_board.sh user@rdk-host m &&
bash recipes/deploy_board.sh user@rdk-host l
```

脚本把板端运行代码复制到该账号的 `~/sddf-rdkx5/`，把各尺寸的 BIN 放进同一个 `models/`。部署任意一个尺寸即可启动网页。

## 3. 在 RDK 上启动服务

用同一个账号 SSH 登录 RDK，在 **RDK 终端**启动网页服务。

```bash
cd ~/sddf-rdkx5
python3 web/server.py
```

保持服务运行。在 **开发机另开一个终端**，建立 SSH 转发。

```bash
ssh -N -L 8765:127.0.0.1:8765 user@rdk-host
```

打开 [检测网页](http://127.0.0.1:8765/)，选择已部署的尺寸，上传图片或视频并运行检测。服务启动时读取可用模型，新增 BIN 后重启服务即可在网页中切换。也可以在开发机查询服务状态。

```bash
curl -fsS http://127.0.0.1:8765/api/health
```

响应中的 `status` 应为 `ready`。`models` 里的 `s`、`m`、`l` 分别对应 SDDF-S、SDDF-M、SDDF-L。

## 📚 更多用法

开发时的板端评测脚本、FP32 基线、三种精度的配置与压测脚本见[原始实现及校验清单](reference/README.md)。

- 如需**通过 API 检测、测 FPS 或配置常驻服务**，见 [RDK 部署与验证](docs/rdk.md)。测速脚本用同一张图测 1 和 8 个 worker 的板端吞吐量。
- 如需与 **DOSOD、YOLO-World 或常规 YOLO** 比较，见 [对比模型配置](docs/baselines.md)。DOSOD 和 YOLO-World 可以使用同一套 OVCOD-D 87 类提示词。配置文本编码器后，YOLO-World 还支持输入自定义类别。

原始权重、全量数据集图片和厂商工具链通过对应的脚本或发布渠道获取。仓库代码沿用 SDDF 的 [GPL-3.0 许可证](LICENSE)，外部资源适用各自的许可。
