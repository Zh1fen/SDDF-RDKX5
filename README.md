# SDDF on RDK X5

把 **SDDF-S / M / L** 编译成 RDK X5 可运行的混合精度 BIN，在板上用网页或 HTTP API 检测图片。训练代码和原始权重见 [SDDF 上游项目](https://github.com/Zh1fen/SDDF)。

## 运行前

| 在哪里 | 要准备什么 |
| --- | --- |
| 开发机 | x86-64 Linux，或 Windows 上的 WSL 2 Ubuntu。安装 Docker Engine，编译用 CPU 即可。 |
| RDK X5 | 能通过 SSH 登录，使用 RDK OS 自带的系统 Python 和 BPU 运行时。 |

Docker 只在开发机上用。首次安装或遇到镜像下载问题，见 [WSL 2 / Linux 编译指南](docs/build.md)。

## 1. 在开发机编译模型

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

一次编译三个尺寸时，运行下面的命令。

```bash
bash recipes/sddf/build.sh all
```

编译成功后会打印 `BIN:` 和路径。每个尺寸的构建目录还保留用于编译的 ONNX、`build.log` 和 `artifacts.sha256`。

## 2. 从开发机部署到 RDK

把 `user@rdk-host` 替换为你的 RDK 用户名和 IP 地址。在开发机的仓库根目录运行部署脚本，最后一个参数填已编译的尺寸 `s`、`m` 或 `l`。下面以 SDDF-M 为例。

```bash
bash recipes/deploy_board.sh user@rdk-host m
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

打开 [检测网页](http://127.0.0.1:8765/)，选择已部署的尺寸，上传一张图片并运行检测。服务启动时读取可用模型，新增 BIN 后重启服务即可在网页中切换。也可以在开发机查询服务状态。

```bash
curl -fsS http://127.0.0.1:8765/api/health
```

响应中的 `status` 应为 `ready`。`models` 里的 `s`、`m`、`l` 分别对应 SDDF-S、SDDF-M、SDDF-L。

## 更多用法

- 如需**通过 API 检测、测 FPS 或配置常驻服务**，见 [RDK 部署与验证](docs/rdk.md)。测速脚本用同一张图测 1 和 8 个 worker 的板端吞吐量。
- 如需与 **DOSOD、YOLO-World 或常规 YOLO** 比较，见 [对比模型配置](docs/baselines.md)。DOSOD 和 YOLO-World 可以使用同一套 OVCOD-D 87 类提示词。配置文本编码器后，YOLO-World 还支持输入自定义类别。

模型权重、ONNX/BIN、数据集图片和厂商工具链通过对应的脚本或发布渠道获取。仓库代码沿用 SDDF 的 [GPL-3.0 许可证](LICENSE)，外部资源适用各自的许可。
