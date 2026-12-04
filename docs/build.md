# 在 WSL 2 或 Linux 上编译 SDDF

在 x86-64 Linux 或 Windows WSL 2 Ubuntu 中操作。示例使用 OpenExplorer X5 CPU 工具链 **v1.2.8**，容器内为 Ubuntu 20.04，开发机使用的是 WSL Ubuntu 24.04。先按厂商文档安装或导入对应镜像，并确认当前用户可以运行 Docker。

```bash
docker image inspect openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
git clone https://github.com/Zh1fen/sddf-rdkx5.git
cd sddf-rdkx5
git clone https://github.com/Zh1fen/SDDF.git repo
git -C repo checkout eaaf9335d79abbe237350cc5f1c23d08188e3d80
bash recipes/fetch_assets.sh s
```

`fetch_assets.sh` 从 ModelScope 取 SDDF checkpoint、OVCOD-D 标注和 tokenizer。抽样脚本使用 HTTP Range 下载图像，并按 ZIP 的 CRC 验证内容。编译校准使用训练集 48 张图，浮点导出检查使用测试集中的样例。

## 准备导出环境

在同一个工具链镜像内创建隔离的导出环境。MMYOLO 0.6.0 的版本检查需要允许该导出环境使用 MMCV 2.1.0。

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace --entrypoint bash \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 -euc '
python3.10 -m venv .export-env
p=.export-env/bin/python
"$p" -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
"$p" -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
"$p" -m pip install -r recipes/requirements-export.txt
sed -i "s/mmcv_version < digit_version(mmcv_maximum_version)/mmcv_version <= digit_version(mmcv_maximum_version)/" \
  .export-env/lib/python3.10/site-packages/mmyolo/__init__.py
'
```

## 导出、量化和编译

```bash
bash recipes/sddf/build.sh s
```

对 M、L 分别运行 `bash recipes/fetch_assets.sh m`、`bash recipes/sddf/build.sh m`，或将参数换为 `l`。同一工作目录内依次编译不同尺寸，因为它们使用同一个校准目录。

| 产物 | SDDF-S 路径 |
| --- | --- |
| 重写后的 ONNX | `build/sddf-s/sddf-s-sf-glu-bpu.onnx` |
| X5 BIN | `build/sddf-s/output/sddf-s-sf-glu-bpu.bin` |
| 量化与编译配置 | [recipes/sddf/mapper-s.yaml](../recipes/sddf/mapper-s.yaml) |

导出流程从 checkpoint 计算 OVCOD-D 文本/子描述原型，先导出视觉和回归子图，再合并分类、门控与回归。编译前将图中的 SF-GLU 峰值索引计算改写为 Bayes-E 支持的运算。校准根据训练图像的激活范围计算量化参数，配置中为部分对误差敏感的节点指定 INT16。最终模型由一个 BIN 加载。

编译完成后按 [板端部署步骤](rdk.md) 复制 BIN 并启动服务。
