# 在 WSL 2 或 Linux 上编译 SDDF

[项目首页](../README.zh-CN.md) &nbsp; / &nbsp; [部署指南](deploy.md) · [评测](benchmark.md)

开发机使用 **x86-64 Linux**。实测宿主是 WSL 2 Ubuntu 24.04，Docker 容器使用厂商的 Ubuntu 20.04 + Python 3.10 + **OpenExplorer X5 CPU v1.2.8**。开发机用 CPU 即可完成转换。RDK X5 使用板端自带的 BPU 运行时。建议给开发环境预留至少 25 GB 空间，编译多个尺寸时多留一些。[地瓜机器人 v1.2.8 工具链](https://developer.d-robotics.cc/rdk_x_doc/en/Advanced_development/toolchain_development/rdk_x5/oe_toolchain_v1.2.8)

## 1. 准备 Docker

如果使用 Windows，在 PowerShell 中安装并打开 WSL 2。

```powershell
wsl --install -d Ubuntu-24.04
wsl -l -v
wsl -d Ubuntu-24.04
```

下面在 Ubuntu 终端中执行。已有能运行的 Docker Engine 可跳过安装，直接运行 `docker info`。使用 WSL 时把仓库放在 Linux 的 `~` 下。

```bash
sudo apt update
sudo apt install -y docker.io git curl ca-certificates python3 util-linux
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
newgrp docker
docker info
```

在 WSL 中如果 `systemctl` 提示 PID 1 不是 systemd，按微软文档在 Ubuntu 的 `/etc/wsl.conf` 设置 `[boot]` 下的 `systemd=true`，从 Windows PowerShell 运行 `wsl --shutdown`，再进入 Ubuntu。使用官方 Docker Engine 软件源的步骤也可直接参考 Docker 的安装文档。[微软 WSL systemd 文档](https://learn.microsoft.com/windows/wsl/systemd) · [Docker Engine Ubuntu 安装](https://docs.docker.com/engine/install/ubuntu/)

## 2. 拉取官方镜像并准备导出环境

进入本仓库根目录运行。脚本直接使用官方镜像 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`。镜像自带 `hb_mapper` 和编译依赖。`repo/` 保存固定版本的 SDDF 源码，`.export-env/` 保存导出 ONNX 所需的 Torch、MMCV 等 Python 依赖。这个虚拟环境在官方容器里创建，并挂载给后续导出步骤。重复运行会复用官方镜像、源码和虚拟环境。

```bash
bash recipes/prepare.sh
```

已有 OpenExplorer 镜像时会直接使用。若 Docker Hub 下载失败，可从官方地址下载镜像归档并载入，然后重跑上一条命令。

```bash
curl -fL --retry 3 -o openexplorer-x5-cpu-v1.2.8.tar.gz \
  'https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz'
docker load -i openexplorer-x5-cpu-v1.2.8.tar.gz
docker image inspect openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
bash recipes/prepare.sh
```

初次准备需要访问 GitHub、PyPI、PyTorch 和 OpenMMLab 的下载源。如果容器需要代理，在开发机按 Docker 文档配置容器代理后重试。预先下载好的依赖 wheel 可放进 `downloads/wheels/`，脚本会使用这些文件安装对应的包。依赖与下载源见 [requirements-export.txt](../recipes/requirements-export.txt)。[Docker 容器代理配置](https://docs.docker.com/engine/cli/proxy/)

## 3. 下载资产并编译

```bash
bash recipes/sddf/build.sh s
# 可单独构建 m、l，也可依次构建三个尺寸
bash recipes/sddf/build.sh all
# 同一个尺寸只导出一次 ONNX
bash recipes/sddf/build.sh s --precision all
# S、M、L 各编三档，共 9 个 BIN
bash recipes/sddf/build.sh all --precision all
```

用自己的 SDDF checkpoint 时，传入与尺寸对应的 `.pth` 路径。

```bash
bash recipes/sddf/build.sh s ~/weights/my-sddf-s.pth
```

默认构建会从 ModelScope 下载所选尺寸的 checkpoint。构建还会补齐 OVCOD-D 标注和 CLIP tokenizer，并用 [发布资产校验表](../recipes/assets.sha256) 校验。SDDF checkpoint 自带 CLIP 权重。脚本按固定抽样表下载 48 张训练图用于校准和 24 张测试图用于验证。已有文件会先校验再复用。ONNX 导出使用 PyTorch 2.1.2 和通过校验的上游权重，量化编译使用镜像自带的 Python 环境。

样本默认通过 HTTP Range 从 ZIP 中按需下载。如果网络或代理无法传输 Range，可以把 [官方图像归档](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/resolve/master/images) 保存为本地文件，再运行下面的命令。

```bash
SDDF_IMAGES_ZIP="$HOME/Downloads/OVCOD-D-images.zip" bash recipes/sddf/build.sh s
```

只下载资产时可以执行 `bash recipes/fetch_assets.sh s`。资产准备完后，转换容器关闭网络。编译会占用当前工作目录的共享校准缓存，在同一个目录内按尺寸顺序运行即可。

| 产物 | SDDF-S 路径 |
| --- | --- |
| 重写后的 ONNX | `build/sddf-s/sddf-s-sf-glu-bpu.onnx` |
| 混合精度 BIN | `build/sddf-s/output/sddf-s-sf-glu-bpu.bin` |
| INT8 BIN | `build/sddf-s/int8/output/sddf-s-int8.bin` |
| INT16 优先 BIN | `build/sddf-s/int16/output/sddf-s-int16.bin` |
| 构建日志与产物校验 | `build/sddf-s/build.log`、`build/sddf-s/artifacts.sha256` |
| 量化配置 | [recipes/sddf/mapper-s.yaml](../recipes/sddf/mapper-s.yaml) |

导出从 checkpoint 计算 OVCOD-D 文本和子描述原型，先导出视觉与回归子图并和原始 PyTorch 结果比较，再合并分类、门控与回归。编译前把 SF-GLU 峰值索引改写为 Bayes-E 支持的运算。混合精度配置为部分对误差敏感的节点指定 INT16，其余节点按编译器配置量化。编译完成后按[部署步骤](deploy.md#部署自己编译的-bin)把 BIN 传到板子上。

## 4. 选择量化精度

[precision.py](../recipes/sddf/precision.py) 从对应尺寸的模板生成每档的 `mapper.yaml`。三档固定使用同一套 48 张图和 99.995% 分位数。

| 参数 | 编译方式 |
| --- | --- |
| `--precision mixed`（默认） | 给峰值选择、特征归一化和分类等敏感节点指定 INT16 |
| `--precision int8` | 移除节点的 INT16 指定，采用工具链的默认位宽 |
| `--precision int16` | 在混合精度配置上优先将卷积输入和输出设为 INT16，部分节点仍用 INT8 |

每档的 `graph.json` 都记录 BPU 子图数、CPU 节点数、实际位宽和余弦相似度统计。编译脚本会检查模型是否仅有一个 BPU 子图、零个 CPU 节点。图片预处理、框解码和 NMS 仍由板端 CPU 完成。

用 `bash recipes/deploy_board.sh --precision all user@rdk-host s` 部署同一尺寸的三档。把 `s` 改成 `all` 即可部署全部九个 BIN。[评测指南](benchmark.md)给出了逐个测 AP 和 FPS 的命令。
