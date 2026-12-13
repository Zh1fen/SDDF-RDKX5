# RDK X5 网页服务与 API

[项目首页](../README.zh-CN.md) &nbsp; / &nbsp; [部署指南](deploy.md) · [评测](benchmark.md) · [对比模型](baselines.md)

第一次上板，先按 [部署指南](deploy.md) 跑通网页。要从局域网直接访问，可以用 `--host 0.0.0.0 --allow 192.168.1.0/24` 启动服务，把示例网段换成自己的网段。部署目录可通过 `recipes/deploy_board.sh` 的第三个参数指定。

## 摄像头实时检测

在板上启动服务后，在电脑终端运行下面的命令。把 `user@rdk-host` 换成板子的 SSH 地址。已经按部署指南做过转发的话，直接打开网页。

```bash
ssh -NT -L 127.0.0.1:8765:127.0.0.1:8765 user@rdk-host
```

打开[本机入口](http://127.0.0.1:8765/)，选好模型和画面来源，点击“开启摄像头并检测”。

| 画面来源 | 操作 |
| --- | --- |
| 电脑摄像头 | 在浏览器里允许视频访问。浏览器把采样帧发给板子推理。 |
| RDK 摄像头 | 把 USB 摄像头接到板子上。板端采集 RGB 画面、运行模型，返回同一帧的图像和检测框。 |

切换模型后，下一帧会使用新模型。画面上方显示模型、量化精度和推理 FPS。网页实际刷新速度还取决于采集、编码和传输。点击“停止检测”、切换来源或将页面转到后台会停止送帧。最后一个客户端停止请求约 1.5 秒后，板子释放摄像头。

板端摄像头只允许通过本机回环地址访问。局域网直连可用本地文件。默认采集 `/dev/video0`，其他设备用 `python3 web/server.py --camera /dev/video2` 指定。用 `--camera off` 可以关闭板端采集。遇到设备打不开，先检查 `ls -l /dev/video*`，确认服务用户有 `video` 组权限，摄像头也没有被其他程序占用。

## 检测本地视频

把浏览器能播放的 MP4 或 WebM 拖进预览区，选好模型，点击“开始检测”。想看最靠前的一个框，把“最多显示”设为 1。检测中可以暂停、继续或更换文件。 也可以点“实拍视频”里的夜鹰、杓鹬或蝗虫，直接用当前模型检测。

浏览器在本地播放视频，把当前画面转成 JPEG 发给板子的 `/api/detect`，收到结果后再取下一帧。每个框都画在送检的那一帧上。画面显示模型、量化精度和推理 FPS。FPS 等于最近最多 15 个采样帧的数量乘以 1000，再除以这些帧的 `inference_ms` 总和。网页刷新速度还受解码、网络和前后处理耗时影响。

## 验证与性能测试

在板端进入 `~/sddf-rdkx5/`，用自带的猫头鹰样图检查服务。

```bash
curl -fsS http://127.0.0.1:8765/api/health
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @web/sample.jpg \
  'http://127.0.0.1:8765/api/detect?model=s&confidence=0.01&limit=5'
```

`health` 应包含 `s`；检测响应应包含 `model_id`、图像尺寸、耗时和 `detections`。根据照片内容，检测列表可以为空。

在板端用同一张真实图测纯运行时吞吐量，保持图像、RDK 系统版本和散热条件一致。

```bash
bash recipes/benchmark_board.sh models/sddf-s-sf-glu-bpu.bin web/sample.jpg results/speed-s
```

脚本用与部署代码相同的预处理生成 640×640 NV12，分别用 `hrt_model_exec perf` 的 1 和 8 个 worker 跑 200 帧，记录 FPS、平均延迟和输入哈希。对比包含预处理、解码和 NMS 的耗时，可看下方的 API `processing_ms`。

要测完整 OVCOD-D 测试集的 AP 和 1/8 worker FPS，在开发机运行 `bash recipes/sddf/evaluate.sh user@rdk-host s`。详见 [评测指南](benchmark.md)。

## HTTP API

`/api/health` 返回当前可选模型、词表与默认阈值。`POST /api/detect` 接收 JPEG、PNG 或 WebP 原始字节，单图最多 12 MiB 和 2,000 万像素。默认原始分数阈值是 **1%**。检测框坐标为原图像素坐标 `[x1, y1, x2, y2]`。`inference_ms` 为调用模型运行时的耗时。`processing_ms` 包含预处理、推理与后处理。服务缓存最近使用的两个模型，切换到未缓存的模型时会先加载 BIN。两个计时字段均从加载完成后开始统计。

SDDF 的网页可显示偏置校正分数，用于阅读单图结果。检测 API、排序与阈值判断使用原始分数。

安装 [YOLO-World 文本编码器](baselines.md#在网页启用自定义提示词) 后，可以用 `prompts` 指定最多 32 个类别。结果返回按顺序去重的 `prompts` 和 `prompt_encoding_ms`。第一次自定义检测还会初始化文本编码器，该耗时计入 `processing_ms`。

```bash
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @web/sample.jpg \
  'http://127.0.0.1:8765/api/detect?model=yolo-world&prompts=owl%2Cbird'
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
