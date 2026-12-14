# 在 RDK X5 上跑 SDDF

[English](deploy.en.md) · **简体中文** &nbsp; · &nbsp; [项目首页](../README.zh-CN.md) / [训练到部署](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.zh-CN.md)

如果你刚在 [SDDF 主仓库](https://github.com/Zh1fen/SDDF#training-and-evaluation) 训完模型，从 [编译自己的权重](#把训练好的-pth-编译成-bin) 开始。只想在板子上试试检测效果，可以直接用下面的发布包。

下面的命令都在**电脑的 Linux 终端**里运行。Windows 用户打开 WSL 的 Ubuntu 终端。先确认电脑能通过 SSH 登录 RDK X5。

## 用现成的 BIN 跑起来

1. 下载 [预编译发布包](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest/download/sddf-rdkx5-release.zip)，解压后进入 `sddf-rdkx5` 目录。你会看到 `recipes/` 和 `models/`。
2. 把下面第一行换成你平时 SSH 登录板子用的用户名和 IP，然后运行两行命令。

   ```bash
   BOARD=user@192.168.1.50
   bash recipes/deploy_board.sh "$BOARD" all
   ```

   这一步会把网页、五张试用图和九个 BIN 复制到板上的 `~/sddf-rdkx5/`。

3. 在同一个终端运行下面这条命令，启动板上的服务并把网页转发到电脑。

   ```bash
   ssh -t -L 8765:127.0.0.1:8765 "$BOARD" "cd ~/sddf-rdkx5 && python3 web/server.py"
   ```

   浏览器打开 [127.0.0.1:8765](http://127.0.0.1:8765/)。先选 SDDF-S，再点一张猫头鹰或蝴蝶样图。图上出现检测框，就可以上传自己的图片了。用完在终端按 `Ctrl+C` 退出。

发布包附带 S、M、L 各三档。第一次用，先选混合精度。想比较速度和 AP，可以查包里的 `models/metrics.csv`。

**检测视频** 拖入 MP4 或 WebM，点“开始检测”。[视频操作与 FPS 说明](rdk.md#检测本地视频) 也可以点“实拍视频”里的夜鹰、杓鹬或蝗虫，直接用当前模型检测。

**实时检测**　从[本机入口](http://127.0.0.1:8765/)选择电脑或 RDK 摄像头，点“开启摄像头并检测”。[连接与设置](rdk.md#摄像头实时检测)

## 把训练好的 PTH 编译成 BIN

训练在 [SDDF 主仓库](https://github.com/Zh1fen/SDDF#training-and-evaluation) 进行。训练完成后，从 `work_dirs/` 选出要部署的 `.pth`，例如验证集 AP 最好的那份，把它复制到装有 Docker 的开发机。编译用 CPU 就能跑，Docker 装在开发机上，板子用 RDK OS 自带的运行环境。

下面以 SDDF-S 为例。把最后一行的路径换成你的 checkpoint 路径。

如果已经克隆了 SDDF 训练仓库，在它的根目录运行 `git submodule update --init deployment/rdkx5`，然后 `cd deployment/rdkx5`。接下来直接从下面的 `bash recipes/prepare.sh` 开始。也可以单独克隆部署仓库，运行完整命令。

```bash
git clone https://github.com/Zh1fen/SDDF-RDKX5.git
cd SDDF-RDKX5
bash recipes/prepare.sh
bash recipes/sddf/build.sh s ~/weights/my-sddf-s.pth
```

脚本先把权重导出成 ONNX，再用 OVCOD-D 训练集的 48 张样图做校准，最后调用地瓜机器人的工具链编译出板子能加载的 BIN。产物都在 `build/sddf-s/`：

| 文件 | 用途 |
| --- | --- |
| `sddf-s-sf-glu-bpu.onnx` | 送入量化编译器的 ONNX |
| `output/sddf-s-sf-glu-bpu.bin` | 上板推理用的 BIN |
| `build.log` | 导出、校准和编译日志 |

M 和 L 用相应尺寸的 checkpoint，把命令里的 `s` 换成 `m` 或 `l`。想用官方权重试编译，运行 `bash recipes/sddf/build.sh s`，脚本会自动下载。Docker 安装、工具链和模型导出的细节见 [编译指南](build.md)。

想比较三档精度，在编译命令末尾加上 `--precision all`。INT8 和 INT16 优先版分别放在同一构建目录的 `int8/output/` 和 `int16/output/` 下。用 `bash recipes/deploy_board.sh --precision all "$BOARD" s` 一次传三份到板子上。

## 部署自己编译的 BIN

编译完成后，在同一个目录里执行下面的命令。把第一行改成板子的 SSH 地址。部署 M 或 L 时，把第二行的 `s` 换成对应尺寸。

```bash
BOARD=user@192.168.1.50
bash recipes/deploy_board.sh "$BOARD" s
ssh -t -L 8765:127.0.0.1:8765 "$BOARD" "cd ~/sddf-rdkx5 && python3 web/server.py"
```

打开 [检测网页](http://127.0.0.1:8765/)，选择刚部署的尺寸，拿一张图试跑。需要通过 HTTP 调用模型时，见 [板端 API 文档](rdk.md)。

## 测精度和速度

按 `Ctrl+C` 停止网页服务，确认开发机和板子都装了 `rsync`。回到开发机的部署仓库目录，沿用前面的 `BOARD`。使用发布包直接评测时，先运行 `bash recipes/prepare.sh`。

```bash
bash recipes/sddf/evaluate.sh "$BOARD" s
```

脚本用 RDK 跑完 OVCOD-D 的 4,354 张测试图，再在开发机算 AP。它还会记录板上用 1 和 8 个 worker 时的 FPS。结束后到 `results/evaluation/s/` 找本次运行的 `metrics.json`。想给发布包里的 INT8 或 INT16 优先档复测，也可以在命令最后指定对应的 BIN 路径。[评测命令和结果说明](benchmark.md)
