# 开发与板测原件

目录按来源保留原实验路径。可在本目录运行 `sha256sum -c SHA256SUMS` 校验原件。

| 需要核对的内容 | 原件 |
| --- | --- |
| 实际板测的 S、M、L 三种精度，1 和 8 线程 FPS、全测试集预测 | `rdk/sddf-{s,m,l}-quant/board/{benchmark.sh,predict.py}` |
| 开发机 LVIS AP 评分、Fixed AP 评分 | `wsl/work/ap/measure.py`、`wsl/work/high-precision-benchmark/fixed_ap.py` |
| PyTorch FP32 基线推理、环境和评分入口 | `wsl/pytorch-eval/` |
| S/M/L 原始量化配置、后续校准对照 | `wsl/sddf-{s,m,l}-quant/build/`、`wsl/work/quantization-audit/` |
| RDK 上的 S 模型持续压测 | `rdk/sddf-s-quant/board/stress.sh` |
| 板端推理、诊断与运行中的网页实现 | `rdk/deploy/`、`rdk/accelerated/`、`rdk/web/` |

这些原件保留当时的模型命名、目录布局和环境依赖。例如旧测速入口读取预生成的 NV12，FP32 入口依赖 CUDA 运行时和上游 SDDF。用新 checkout 评测刚编译的 BIN 请从[评测指南](../docs/benchmark.md)开始。原始权重、数据、第三方环境和中间模型需另外准备。
