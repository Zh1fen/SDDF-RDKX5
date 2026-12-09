# SDDF on RDK X5

把 **SDDF-S / M / L** 编译成 RDK X5 可运行的混合精度 BIN，在板上用网页或 HTTP API 检测图片。训练代码和原始权重见 [SDDF 上游项目](https://github.com/Zh1fen/SDDF)。

## 运行前

| 在哪里 | 要准备什么 |
| --- | --- |
| 开发机 | x86-64 Linux，或 Windows 上的 WSL 2 Ubuntu。安装 Docker Engine，编译用 CPU 即可。 |
| RDK X5 | 能通过 SSH 登录，使用 RDK OS 自带的系统 Python 和 BPU 运行时。 |

Docker 只在开发机上用。首次安装或遇到镜像下载问题，见 [WSL 2 / Linux 编译指南](docs/build.md)。

## 1. 在开发机编译 SDDF-S

在开发机终端进入仓库根目录（包含 `recipes/` 的目录）。下面第一条命令拉取或复用官方 OpenExplorer X5 CPU v1.2.8 镜像，并准备固定版本的 SDDF 源码和导出依赖。第二条命令从 ModelScope 下载并校验权重与校准样本，然后导出 ONNX、量化并编译。

```bash
bash recipes/prepare.sh
bash recipes/sddf/build.sh s
```

编译成功后会打印 `BIN:` 和文件路径。SDDF-S 的产物位于 `build/sddf-s/`。

| 产物 | 文件 |
| --- | --- |
| RDK X5 模型 | `output/sddf-s-sf-glu-bpu.bin` |
| 用于编译的 ONNX | `sddf-s-sf-glu-bpu.onnx` |
| 构建日志和文件校验值 | `build.log`、`artifacts.sha256` |

## 2. 从开发机部署到 RDK

把 `user@rdk-host` 替换为你的 RDK 用户名和 IP 地址。在开发机的仓库根目录运行部署脚本。

```bash
bash recipes/deploy_board.sh user@rdk-host s
```

脚本把板端运行代码复制到该账号的 `~/sddf-rdkx5/`，把 BIN 放进其中的 `models/`。只部署 SDDF-S 就可以启动网页。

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

打开 [检测网页](http://127.0.0.1:8765/)，选择 SDDF-S，上传一张图片并运行检测。也可以在开发机查询服务状态。

```bash
curl -fsS http://127.0.0.1:8765/api/health
```

响应中的 `status` 为 `ready`，且 `models` 包含 `s`，就表示服务已识别到 SDDF-S。

## 更多用法

- **编译 SDDF-M / L**时，把编译和部署命令中的 `s` 改为 `m` 或 `l`。`bash recipes/sddf/build.sh all` 会依次编译三个尺寸，每个尺寸单独部署。
- 如需**通过 API 检测、测 FPS 或配置常驻服务**，见 [RDK 部署与验证](docs/rdk.md)。测速脚本用同一张图测 1 和 8 个 worker 的板端吞吐量。
- 如需与 **DOSOD、YOLO-World 或常规 YOLO** 比较，见 [对比模型配置](docs/baselines.md)。DOSOD 和 YOLO-World 可以使用同一套 OVCOD-D 87 类提示词。配置文本编码器后，YOLO-World 还支持输入自定义类别。

模型权重、ONNX/BIN、数据集图片和厂商工具链通过对应的脚本或发布渠道获取。仓库代码沿用 SDDF 的 [GPL-3.0 许可证](LICENSE)，外部资源适用各自的许可。
