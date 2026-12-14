# 评测编译后的 SDDF BIN

[项目首页](../README.zh-CN.md) &nbsp; / &nbsp; [编译](build.md) · [板端服务](rdk.md) · [完整报告](evaluation.html)

在 **开发机的仓库根目录** 运行。可以使用发布包中的 BIN，也可以按 [编译指南](build.md) 生成一个。先在开发机和板子上装好 `rsync`。使用发布包时，先在开发机运行 `bash recipes/prepare.sh`。把 `user@rdk-host` 换成你的 RDK 用户名和 IP 地址。

```bash
bash recipes/sddf/evaluate.sh user@rdk-host s
```

尺寸参数可用 `s`、`m` 或 `l`。脚本默认优先使用本地编译的同尺寸 BIN，其次使用发布包里的混合精度 BIN。也可以显式指定同尺寸的量化文件。

```bash
bash recipes/sddf/evaluate.sh user@rdk-host s models/sddf-s-int8.bin
```

脚本把当前编译出的 BIN 和评测文件传到 RDK 的 `~/sddf-rdkx5-eval/`。板端用系统 Python 和 `hrt_model_exec` 做推理与测速。开发机用编译时已准备好的官方 OpenExplorer 镜像和 LVIS 0.5.3 评分。评测直接使用 BIN，可以在启动网页服务前运行。

用 `bash recipes/sddf/build.sh all --precision all` 编好九个 BIN 后，按顺序评测。每个 BIN 单独生成一份 `metrics.json`，其中 `model_sha256` 对应实际送测的文件，`ap_by_category_percent` 按类别 ID 给出 87 类 AP。

```bash
BOARD=user@rdk-host
for size in s m l; do
  for file in "output/sddf-$size-sf-glu-bpu.bin" "int8/output/sddf-$size-int8.bin" "int16/output/sddf-$size-int16.bin"; do
    bash recipes/sddf/evaluate.sh "$BOARD" "$size" "build/sddf-$size/$file" || break 2
  done
done
```

## 数据准备和依赖

- 开发机和 RDK 都需要 `rsync`。Ubuntu 或 RDK OS 上缺少时，可以运行 `sudo apt install -y rsync`。RDK 还需能运行 `hrt_model_exec`，并在系统 Python 中导入 `cv2` 和 `hbm_runtime`。
- 首次评测需要完整的 OVCOD-D 测试集。脚本从 ModelScope 下载并校验测试标注，也会复用已有的有效标注。有缺失的测试图时，脚本自动下载 [ModelScope 图像 ZIP](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D/resolve/master/images) 到 `downloads/ovcod-images.zip`，只解包所需的 4,354 张测试图。ZIP 约 2.3 GB，解包后的测试图约 1 GB。RDK 缓存测试图，后续评测只同步新增或发生变化的文件。
- 已有官方 ZIP 时可以直接复用。脚本也会复用已放入 `downloads/ovcod/images/test/` 的完整测试集。

```bash
SDDF_IMAGES_ZIP="$HOME/Downloads/OVCOD-D-images.zip" bash recipes/sddf/evaluate.sh user@rdk-host s
```

## 测试口径和产物

- **AP** 使用 OVCOD-D 全量 `test` 划分的 4,354 张图、87 类。板端使用 640×640 输入、原始分数阈值 0.001、NMS IoU 0.7，每张图最多保留 300 个检测框。开发机按 LVIS bbox AP 计算，IoU 为 0.50–0.95。脚本校验预测覆盖全部测试图。
- **FPS** 复用 [完整评测报告](evaluation.html) 使用的 `COD10K-CAM-3-Flying-53-Bird-3241.jpg`。板端将图片转为 640×640 NV12，分别用 1 和 8 个 worker 测两轮，每轮先预热 8 帧，再测 200 帧。FPS 是同一个 BIN 的运行时吞吐。测量时保持板上空闲。

每次运行会在开发机的 `results/evaluation/<尺寸>/run-*/` 下创建独立结果目录，并打印路径。

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | AP、AP_base、AP_novel、1/8 worker 的平均 FPS 和延迟，以及输入文件的 SHA-256 |
| `predictions.jsonl.gz` | 全量测试集的逐图检测结果 |
| `speed/round-*/` | 每轮测速与预热日志、NV12 输入和输入校验值 |
| `model.sha256` | 本次评测的 BIN 校验值 |

如果已有 BIN 和一张图片，只测速度可在 RDK 上直接运行下面的命令。脚本每次测一轮 1 worker 和一轮 8 workers。

```bash
cd ~/sddf-rdkx5
bash recipes/benchmark_board.sh models/sddf-s-sf-glu-bpu.bin web/sample.jpg results/speed-s
```
