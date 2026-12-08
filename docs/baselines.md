# 对比模型与词表

SDDF、DOSOD、YOLO-World 使用 OVCOD-D 的 [87 个类别主提示词](../web/labels.json)，保留原始类别顺序。SDDF 另外使用其文本分支里的子描述。网页的「查看提示词」显示当前模型的主词表。常规 YOLOv5s、YOLOv8n、YOLO11m 和 YOLO12n 使用 COCO 80 类。

## DOSOD-S / M / L

用 [DOSOD 官方源码](https://github.com/D-Robotics-AI-Lab/DOSOD)、[ModelScope 权重](https://www.modelscope.cn/models/D-Robotics/DOSOD) 和 [CLIP 配置及权重](https://www.modelscope.cn/models/openai-mirror/clip-vit-base-patch32)。先按 [WSL 流程](build.md) 准备 OpenExplorer、Python 依赖与 OVCOD-D 样本。

```bash
git clone https://github.com/D-Robotics-AI-Lab/DOSOD.git ovcod-baselines/DOSOD
git -C ovcod-baselines/DOSOD checkout c50129b5badf6ed7bb85e692ab493d8bdb58da6a
mkdir -p ovcod-baselines/weights ovcod-baselines/clip
cp downloads/clip-tokenizer/* ovcod-baselines/clip/
```

下载所需尺寸的 `dosod_mlp3x_s.pth`、`dosod_mlp3x_m.pth` 或 `dosod_mlp3x_l.pth` 到 `ovcod-baselines/weights/`，将 CLIP 的 `pytorch_model.bin` 放在 `ovcod-baselines/clip/`。在已配置的 Linux 导出环境里依次运行下列命令，按需替换尺寸。

```bash
scale=s
image=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  -e HF_HUB_OFFLINE=1 --entrypoint /workspace/.export-env/bin/python "$image" \
  ovcod-baselines/export_dosod.py "$scale"
docker run --rm --network none --shm-size=2g -v "$PWD:/workspace" -w /workspace/ovcod-baselines \
  --entrypoint hb_mapper "$image" makertbin -c "mapper-$scale.yaml" --model-type onnx
```

导出脚本将 87 个提示词重参数化进检测头，并用 48 张训练图做校准，采用官方 X5 INT8 配方。将生成的 `ovcod-baselines/compiled-s/dosod-s-ovcod87-int8.bin` 放进板端 `models/`。M、L 的路径按尺寸替换。

## YOLO-World

RDK OS 官方 Python 示例目录在 `/app/pydev_demo/05_open_instance_seg_sample/01_yolo_world/`。网页使用其中的 `yolo_world.bin`。生成提示词向量时，先把同目录里的 `offline_vocabulary_embeddings.json` 复制到开发机，保存为 `ovcod-baselines/yolo-world-official-embeddings.json`，并按上一节准备 CLIP 和 OVCOD-D 文本。

```bash
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  --entrypoint /workspace/.export-env/bin/python openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 \
  ovcod-baselines/encode_yolo_world.py
```

脚本用官方词向量验证文本编码器，再输出 `web/yolo-world-ovcod87-embeddings.json`。把此文件复制到板端仓库的 `web/` 并重启服务。官方示例 BIN 单次接收 32 个词。页面对一张图运行 `32 + 32 + 23` 三批，合并检测结果，耗时计入三次调用。

### 在网页启用自定义提示词

准备上面用到的 CLIP 文件和官方参考词向量，用同一个导出环境生成文本 ONNX 和 tokenizer。

```bash
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  --entrypoint /workspace/.export-env/bin/python openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 \
  ovcod-baselines/export_text_encoder.py ovcod-baselines/text-runtime
```

将输出的 `clip-text.onnx` 和 `tokenizer.json` 放入板端 `web/text-encoder/`。板端需要 ONNX Runtime 和 Hugging Face Tokenizers。对于已安装 NumPy 1.26.4 的 RDK X5，可把两个库装入服务的私有目录，再重启服务。

```bash
python3 -m pip install --target web/text-encoder/deps --no-deps --only-binary :all: \
  onnxruntime==1.20.1 tokenizers==0.15.2
```

选择 YOLO-World 后输入自定义类别，用逗号或换行分隔。一次最多 32 个类别，留空使用 87 类。「同图对比」使用各模型的默认词表。RDK 的 CPU 负责把文本转成向量并缓存，BPU 运行检测 BIN。

常规 YOLO 使用 RDK OS 在 `/opt/hobot/model/x5/basic/` 提供的模型和 TROS DOSOD 包的 COCO 类别表。服务会显示已安装且依赖齐全的模型。
