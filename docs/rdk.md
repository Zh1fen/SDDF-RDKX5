# 在 RDK X5 上运行图片检测

使用 RDK OS 自带的 BPU 运行时。用系统 Python 检查依赖。

```bash
python3 -c 'import hbm_runtime, cv2, numpy, PIL'
git clone https://github.com/Zh1fen/sddf-rdkx5.git
cd sddf-rdkx5
mkdir -p models
```

将 [开发机编译出的 BIN](build.md) 传入板端的 `models/`。例如在 WSL 仓库根目录运行下面这条命令，把 `user@rdk-host` 换成板子的 SSH 地址。

```bash
scp build/sddf-s/output/sddf-s-sf-glu-bpu.bin user@rdk-host:~/sddf-rdkx5/models/
```

板端启动服务。

```bash
cd ~/sddf-rdkx5
python3 web/server.py
```

在电脑上开另一个终端运行 `ssh -N -L 8765:127.0.0.1:8765 user@rdk-host`，再打开 [检测网页](http://127.0.0.1:8765/) 上传自己的图片。要用局域网直接访问，可给服务加 `--host 0.0.0.0 --allow 192.168.1.0/24`，并把网段换成自己的网段。

服务启动时按文件检查已安装的模型。单独安装 SDDF-S 即可启动。M、L 的文件名分别是 `sddf-m-sf-glu-bpu.bin` 和 `sddf-l-sf-glu-bpu.bin`。要添加 DOSOD 或 YOLO-World，见 [对比模型](baselines.md)。

## HTTP API

```bash
curl -fsS http://127.0.0.1:8765/api/health
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @photo.jpg \
  'http://127.0.0.1:8765/api/detect?model=s&confidence=0.01&limit=5'
```

`/api/health` 返回当前可选模型、词表与默认阈值。检测接口接收 JPEG、PNG 或 WebP 原始字节，单图最多 12 MiB 和 2,000 万像素。默认原始分数阈值是 **1%**。检测框坐标为原图像素坐标 `[x1, y1, x2, y2]`。`inference_ms` 为调用模型运行时的耗时。`processing_ms` 包含预处理、推理与后处理。服务缓存最近使用的两个模型，切换到未缓存的模型时会先加载 BIN。两个计时字段均从加载完成后开始统计。

SDDF 的网页可显示偏置校正分数，用于阅读单图结果。检测 API、排序与阈值判断使用原始分数。

安装 [YOLO-World 文本编码器](baselines.md#在网页启用自定义提示词) 后，可以用 `prompts` 指定最多 32 个类别。结果返回按顺序去重的 `prompts` 和 `prompt_encoding_ms`。第一次自定义检测还会初始化文本编码器，该耗时计入 `processing_ms`。

```bash
curl -fsS -H 'Content-Type: image/jpeg' --data-binary @photo.jpg \
  'http://127.0.0.1:8765/api/detect?model=yolo-world&prompts=domestic%20cat%2Cbicycle%20helmet'
```

## systemd

如果把源码和 `models/` 安装到了 `/opt/sddf-rdkx5`，可使用仓库里的服务单元。它默认绑定板端本机。使用其他代码路径时先调整单元的 `WorkingDirectory`。

```bash
sudo install -m 644 web/sddf-web.service /etc/systemd/system/sddf-web.service
sudo systemctl daemon-reload
sudo systemctl enable --now sddf-web
sudo systemctl status sddf-web
```
