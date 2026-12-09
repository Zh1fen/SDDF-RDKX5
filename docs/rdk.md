# 在 RDK X5 上运行图片检测

使用发布包中的九个 BIN 时，运行 `bash recipes/deploy_board.sh user@rdk-host all`，再在 RDK 上启动下文的服务。需要自行生成 BIN 时，按 [编译流程](build.md) 操作。下面三条命令分别在开发机、RDK 和开发机执行，把 `user@rdk-host` 换成板子的 SSH 地址。

```bash
# 开发机，在仓库根目录
bash recipes/deploy_board.sh user@rdk-host s

# RDK 终端，在 RDK OS 自带的系统 Python 中运行
cd ~/sddf-rdkx5
python3 -c 'import hbm_runtime, cv2, numpy, PIL'
python3 web/server.py

# 开发机的另一个终端
ssh -N -L 8765:127.0.0.1:8765 user@rdk-host
```

现在可以打开 [检测网页](http://127.0.0.1:8765/) 上传图片。局域网直接访问时，可给服务加 `--host 0.0.0.0 --allow 192.168.1.0/24`，把网段换成自己的网段。

`deploy_board.sh` 默认部署到板端账号的 `~/sddf-rdkx5/`。第三个参数可指定家目录下的其他目录名。已有 BIN 时也可以手动把仓库源码复制到 RDK，再将 `sddf-s-sf-glu-bpu.bin` 放入 `models/`。服务启动时检查磁盘上的模型文件，SDDF-S 单独可用。M、L 也可用相同部署命令，分别指定 `m`、`l`。要添加 DOSOD 和 YOLO-World，见 [对比模型](baselines.md)。

## 验证与性能测试

服务启动后，在板端或通过前面的 SSH 转发运行。将 `photo.jpg` 换成与 Content-Type 对应的实际图片文件。

```bash
curl -fsS http://127.0.0.1:8765/api/health
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @photo.jpg \
  'http://127.0.0.1:8765/api/detect?model=s&confidence=0.01&limit=5'
```

`health` 应包含 `s`；检测响应应包含 `model_id`、图像尺寸、耗时和 `detections`。根据照片内容，检测列表可以为空。

在板端用同一张真实图测纯运行时吞吐量，保持图像、RDK 系统版本和散热条件一致。

```bash
bash recipes/benchmark_board.sh models/sddf-s-sf-glu-bpu.bin photo.jpg results/speed-s
```

脚本用与部署代码相同的预处理生成 640×640 NV12，分别用 `hrt_model_exec perf` 的 1 和 8 个 worker 跑 200 帧，记录 FPS、平均延迟和输入哈希。对比包含预处理、解码和 NMS 的耗时，可看下方的 API `processing_ms`。在已有完整仓库和样本目录的板子上，还可运行 `PYTHONPATH=deploy python3 accelerated/run_sparse.py --limit 24`，输出逐图耗时到 `results/x5-full-rerun.json`。24 张测试样本用于部署验证。要测完整 OVCOD-D 测试集的 AP 和 1/8 worker FPS，在开发机运行 `bash recipes/sddf/evaluate.sh user@rdk-host s`。详见 [评测指南](benchmark.md)。

## HTTP API

`/api/health` 返回当前可选模型、词表与默认阈值。`POST /api/detect` 接收 JPEG、PNG 或 WebP 原始字节，单图最多 12 MiB 和 2,000 万像素。默认原始分数阈值是 **1%**。检测框坐标为原图像素坐标 `[x1, y1, x2, y2]`。 `inference_ms` 为调用模型运行时的耗时。`processing_ms` 包含预处理、推理与后处理。服务缓存最近使用的两个模型，切换到未缓存的模型时会先加载 BIN。两个计时字段均从加载完成后开始统计。

SDDF 的网页可显示偏置校正分数，用于阅读单图结果。检测 API、排序与阈值判断使用原始分数。

安装 [YOLO-World 文本编码器](baselines.md#在网页启用自定义提示词) 后，可以用 `prompts` 指定最多 32 个类别。结果返回按顺序去重的 `prompts` 和 `prompt_encoding_ms`。第一次自定义检测还会初始化文本编码器，该耗时计入 `processing_ms`。

```bash
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @photo.jpg \
  'http://127.0.0.1:8765/api/detect?model=yolo-world&prompts=domestic%20cat%2Cbicycle%20helmet'
```

## systemd

长期运行时，把板端目录和 `models/` 安装到 `/opt/sddf-rdkx5`，再安装仓库中的服务单元。默认仅监听板端 localhost，可通过上述 SSH 转发打开网页。

```bash
sudo cp -r ~/sddf-rdkx5 /opt/
sudo install -m 644 /opt/sddf-rdkx5/web/sddf-web.service /etc/systemd/system/sddf-web.service
sudo systemctl daemon-reload
sudo systemctl enable --now sddf-web
sudo systemctl status sddf-web
```
