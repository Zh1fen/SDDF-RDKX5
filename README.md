# SDDF on RDK X5

在地瓜机器人 RDK X5 上运行 **SDDF-S / M / L**。仓库提供单 BIN 的导出、混合精度量化与编译，以及板端网页和检测 API。[SDDF 上游仓库](https://github.com/Zh1fen/SDDF)维护训练代码和原始权重。

## 快速开始

在 x86-64 Linux 或 WSL 2 的 Ubuntu 装好 Docker，进入本仓库，运行下面三条命令。把 `user@rdk-host` 换成板子的 SSH 地址或别名。

```bash
bash recipes/prepare.sh
bash recipes/sddf/build.sh s
bash recipes/deploy_board.sh user@rdk-host s
```

第一条拉取官方 OpenExplorer 镜像、检出固定版本的 SDDF，并把导出所需的 Python 依赖装到仓库的 `.export-env/`。第二条自动准备已校验的权重与校准数据，生成 `build/sddf-s/output/sddf-s-sf-glu-bpu.bin`。第三条把板端运行代码和 BIN 复制到 RDK 用户家目录下的 `sddf-rdkx5/`。在 RDK 上进入这个目录，运行 `python3 web/server.py`，再按 [板端部署与 API](docs/rdk.md) 打开网页或验证接口。

首次安装 Docker、镜像下载失败、ModelScope 下载失败，以及 M/L 的构建方法，见 [WSL 2 与 Linux 编译指南](docs/build.md)。

## 板端功能

- 上传图片或使用 HTTP API。在只安装 SDDF-S BIN 的情况下也可启动服务。
- 用 OVCOD-D 的 87 个类别比较 SDDF、DOSOD 和 YOLO-World，也可接入板载的常规 YOLO。[对比模型配置](docs/baselines.md)
- 给 YOLO-World 输入自定义类别，使用现有 BPU BIN 检测。[自定义提示词](docs/baselines.md#在网页启用自定义提示词)
- 用真实图片进行板端冒烟检查和 1/8 worker 性能测试。[验证与计时方法](docs/rdk.md#验证与性能测试)

模型权重、生成的 ONNX/BIN、数据集图片和厂商工具链由各自的发布渠道提供。源码沿用 SDDF 的 [GPL-3.0 许可证](LICENSE)，外部资源适用各自的许可。
