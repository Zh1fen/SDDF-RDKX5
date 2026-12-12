# 对比模型与词表

[项目首页](../README.zh-CN.md) &nbsp; / &nbsp; [板端服务](rdk.md) · [评测](benchmark.md)

SDDF、DOSOD、YOLO-World 使用 OVCOD-D 的 [87 个类别主提示词](../web/labels.json)，保留原始类别顺序。SDDF 另外使用其文本分支里的子描述。网页的「查看提示词」显示当前模型的主词表。

## 开发机准备

先按 [编译指南](build.md) 准备官方 OpenExplorer 镜像、导出依赖和样本。若已编译过 SDDF，可直接使用已下载的资产。

```bash
bash recipes/prepare.sh
bash recipes/fetch_assets.sh s
mkdir -p ovcod-baselines/clip
cp downloads/clip-tokenizer/* ovcod-baselines/clip/
curl -fL --retry 3 -o ovcod-baselines/clip/pytorch_model.bin \
  'https://www.modelscope.cn/models/openai-mirror/clip-vit-base-patch32/resolve/master/pytorch_model.bin'
```

## DOSOD-S / M / L

使用 [DOSOD 官方源码](https://github.com/D-Robotics-AI-Lab/DOSOD) 和 [ModelScope 权重](https://www.modelscope.cn/models/D-Robotics/DOSOD)。将 `scale` 改为 `s`、`m` 或 `l`。

```bash
git clone https://github.com/D-Robotics-AI-Lab/DOSOD.git ovcod-baselines/DOSOD
git -C ovcod-baselines/DOSOD checkout c50129b5badf6ed7bb85e692ab493d8bdb58da6a
scale=s
mkdir -p ovcod-baselines/weights
curl -fL --retry 3 -o "ovcod-baselines/weights/dosod_mlp3x_$scale.pth" \
  "https://www.modelscope.cn/models/D-Robotics/DOSOD/resolve/master/dosod_mlp3x_$scale.pth"
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  --entrypoint /workspace/.export-env/bin/python \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 ovcod-baselines/export_dosod.py "$scale"
docker run --rm --network none --shm-size=2g -v "$PWD:/workspace" -w /workspace/ovcod-baselines \
  --entrypoint hb_mapper openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 \
  makertbin -c "mapper-$scale.yaml" --model-type onnx
scp "ovcod-baselines/compiled-$scale/dosod-$scale-ovcod87-int8.bin" user@rdk-host:~/sddf-rdkx5/models/
```

导出把 87 个提示词重参数化进检测头，并用与 SDDF 相同的 48 张训练图做校准，采用官方 X5 INT8 配方。复制 BIN 后重启板端服务。

## YOLO-World

网页使用 RDK OS 官方示例中的 `yolo_world.bin`。将示例的参考词向量复制到开发机，由 CLIP 生成一致的 OVCOD-D 词向量。把下面命令中的板端 SSH 地址和安装路径换成自己的。

```bash
example=/app/pydev_demo/05_open_instance_seg_sample/01_yolo_world
scp "user@rdk-host:$example/offline_vocabulary_embeddings.json" \
  ovcod-baselines/yolo-world-official-embeddings.json
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --entrypoint /workspace/.export-env/bin/python \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 ovcod-baselines/encode_yolo_world.py
scp web/yolo-world-ovcod87-embeddings.json user@rdk-host:~/sddf-rdkx5/web/
```

脚本会用官方参考词向量校验文本编码器。复制生成的词向量到板端后重启服务。官方示例 BIN 单次接收 32 个词。默认词表分成 `32 + 32 + 23` 三批，合并检测结果，耗时计入三次调用。

### 在网页启用自定义提示词

使用同一份 CLIP 权重和示例参考向量导出文本编码器。

```bash
docker run --rm --network none -v "$PWD:/workspace" -w /workspace \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --entrypoint /workspace/.export-env/bin/python \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 \
  ovcod-baselines/export_text_encoder.py ovcod-baselines/text-runtime
ssh user@rdk-host 'mkdir -p ~/sddf-rdkx5/web/text-encoder'
scp ovcod-baselines/text-runtime/{clip-text.onnx,tokenizer.json} \
  user@rdk-host:~/sddf-rdkx5/web/text-encoder/
```

板端需要 ONNX Runtime 和 Hugging Face Tokenizers。对于已安装 NumPy 1.26.4 的 RDK X5，可在板端仓库根目录把两个库装入服务的私有目录，再重启服务。

```bash
python3 -m pip install --target web/text-encoder/deps --no-deps --only-binary :all: \
  onnxruntime==1.20.1 tokenizers==0.15.2
```

选择 YOLO-World 后输入自定义类别，用逗号或换行分隔。一次最多 32 个类别，留空使用 87 类。「同图对比」使用各模型的默认词表。RDK 的 CPU 负责把文本转成向量并缓存，BPU 运行检测 BIN。

## 常规 YOLO

YOLOv5s、YOLOv8n、YOLO11m、YOLO12n 使用 RDK OS 在 `/opt/hobot/model/x5/basic/` 提供的 BIN 和 TROS DOSOD 包的 COCO 80 类词表。服务会显示已安装且依赖齐全的模型。
