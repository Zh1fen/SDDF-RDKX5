# SDDF on RDK X5

[![License: GPLv3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![RDK X5 Release](https://img.shields.io/github/v/release/Zh1fen/SDDF-RDKX5?label=RDK%20X5)](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest)

**English** · [简体中文](README.zh-CN.md)

Detect camouflaged objects on RDK X5 with [SDDF](https://github.com/Zh1fen/SDDF). Run one of nine prebuilt models or take your own `.pth` checkpoint through ONNX export, quantization and board inference.

**[Training to deployment](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.md)** &nbsp; · &nbsp; [Deployment guide](docs/deploy.en.md) · [Web demo & API](docs/rdk.md) · [Benchmarking](docs/benchmark.md) · [Full report](docs/evaluation.html)

<p align="center">
  <a href="docs/rdkx5-demo.mp4"><img src="docs/rdkx5-demo.gif" width="608" alt="SDDF-S localizes camouflaged wildlife on RDK X5"></a>
  <br>
  <a href="docs/rdkx5-demo.mp4"><strong>▶ Watch the field demo · 0:52</strong></a> &nbsp; · &nbsp; SDDF-S · INT8 + INT16
</p>

Can you spot the nightjar before the box appears? Four field clips show localization, followed by two side-by-side examples from OVCOD-D. On-screen FPS uses the last 15 board inference times.

## 🚀 Run the prebuilt models on the RDK X5

[Download the release ZIP](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest/download/sddf-rdkx5-release.zip), extract it and enter the directory containing `recipes/` and `models/`. Each size comes in mixed precision, INT8 and INT16-priority builds. Start with mixed-precision SDDF-S.

Use Bash, SSH and SCP on your computer and the system Python and BPU runtime on RDK OS. Set `BOARD` to your SSH address.

```bash
BOARD=user@192.168.1.50
sha256sum -c models/SHA256SUMS
bash recipes/deploy_board.sh "$BOARD" all
ssh -t -L 8765:127.0.0.1:8765 "$BOARD" 'cd ~/sddf-rdkx5 && python3 web/server.py'
```

Open the [web demo](http://127.0.0.1:8765/), try the five [OVCOD-D examples](docs/release.md) or upload your own image. Press `Ctrl+C` to stop the service.

**Try a video.** Drop an MP4 or WebM into the preview and click **开始检测** (Start detection). [Video controls](docs/rdk.md#检测本地视频) Click one of the four field clips under **实拍视频** to try the selected model without uploading a file.

**Live detection** · Open the [forwarded page](http://127.0.0.1:8765/), choose **电脑摄像头** (computer) or **RDK 摄像头** (board), then click **开启摄像头并检测**. [Camera setup in Chinese](docs/rdk.md#摄像头实时检测)

## 📊 RDK X5 benchmarks

The table shows the default mixed-precision builds. All three sizes use the same 48 calibration images and the 99.995th percentile for calibration.

| Model | FP32 AP (.pth) | Mixed-precision AP | Δ AP (points) | 1 worker FPS | 8 workers FPS | BIN (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SDDF-S | 48.64 | 46.21 | -2.43 | 21.62 | 23.05 | 15.20 |
| SDDF-M | 54.61 | 50.76 | -3.85 | 15.30 | 16.00 | 29.45 |
| SDDF-L | 57.33 | 56.25 | -1.07 | 10.58 | 10.92 | 46.76 |

- **Accuracy** is LVIS bounding-box AP on all 4,354 OVCOD-D test images across 87 classes. The FP32 baseline runs the original `.pth` checkpoint in PyTorch. AP differences use unrounded values.
- **Throughput** is measured on the RDK X5 with `hrt_model_exec perf` using the same 640×640 NV12 image. Each worker setting runs twice with 200 frames per run. End-to-end timings also include image preprocessing and postprocessing.

The [full HTML report](docs/evaluation.html) covers all quantization profiles, per-class AP, latency, model sizes, FPS comparisons with DOSOD and YOLO-World-v2, test conditions, and artifact checksums. Open the downloaded report in a browser to export CSV or JSON. Open the [layer-by-layer comparison](docs/quantization.html) to inspect cosine similarity and bit widths for each model.

## Before you start

| Where | Requirements |
| --- | --- |
| Development machine | x86-64 Linux or Ubuntu on WSL 2, with Docker Engine. A CPU is sufficient for compilation. |
| RDK X5 | SSH access and the system Python and BPU runtime that come with RDK OS. |

Docker runs on the development machine. For initial setup or help downloading the image, see the [WSL 2 and Linux build guide](docs/build.md).

## 1. Build the model on your development machine

From an existing SDDF checkout, run `git submodule update --init deployment/rdkx5` at the root, then `cd deployment/rdkx5`.

Open a terminal in the repository root, where the `recipes/` directory is located. The setup script pulls or reuses the official OpenExplorer X5 CPU v1.2.8 image and prepares a pinned revision of the SDDF source and the export dependencies.

```bash
bash recipes/prepare.sh
```

Choose the model size you want. The build script fetches the matching checkpoint and calibration assets from ModelScope, verifies the files, exports the model to ONNX, then quantizes and compiles it.

| Model | Build command | Output BIN |
| --- | --- | --- |
| SDDF-S | `bash recipes/sddf/build.sh s` | `build/sddf-s/output/sddf-s-sf-glu-bpu.bin` |
| SDDF-M | `bash recipes/sddf/build.sh m` | `build/sddf-m/output/sddf-m-sf-glu-bpu.bin` |
| SDDF-L | `bash recipes/sddf/build.sh l` | `build/sddf-l/output/sddf-l-sf-glu-bpu.bin` |

The default is mixed precision. Use `--precision int8`, `--precision int16` or `--precision all` to change it. All three profiles use the same ONNX graph and 48 calibration images.

```bash
bash recipes/sddf/build.sh s --precision all    # SDDF-S × 3
bash recipes/sddf/build.sh all --precision all  # SDDF-S/M/L × 3
```

Each BIN runs as one BPU subgraph. The compiler writes `graph.json`, `build.log` and `artifacts.sha256` alongside the output folder. INT16 priority keeps some operations in INT8.

### Build from your own checkpoint

Choose a `.pth` file from the `work_dirs/` directory created by training in the [SDDF repository](https://github.com/Zh1fen/SDDF#training-and-evaluation), then copy it to your development machine. This example uses SDDF-S.

```bash
bash recipes/sddf/build.sh s ~/weights/my-sddf-s.pth
```

For SDDF-M or SDDF-L, use a checkpoint of the matching size and replace `s` with `m` or `l`. The build still uses 48 OVCOD-D training images for calibration. [Checkpoint deployment guide](docs/deploy.en.md#compile-a-trained-checkpoint)

### Measure AP and FPS after compilation

On your development machine, replace `user@rdk-host` with your board's SSH address. Set the last argument to the model size you built (`s`, `m`, or `l`).

```bash
bash recipes/sddf/evaluate.sh user@rdk-host s
```

The script prepares the full OVCOD-D test split, sends the BIN to the RDK X5, and runs detection and throughput tests with 1 and 8 workers. It copies the predictions back, computes AP on the development machine, and saves the results to `results/evaluation/<size>/run-*/metrics.json`. See the [benchmark guide](docs/benchmark.md) for first-run data setup and standalone speed tests.

To benchmark a BIN from the release, first run `bash recipes/prepare.sh` to set up the evaluation environment. Add the BIN path as the final argument to select a specific quantization profile.

```bash
bash recipes/sddf/evaluate.sh user@rdk-host s models/sddf-s-int8.bin
```

## 2. Deploy from your development machine

In the repository root, replace `user@rdk-host` with your board's SSH username and address. Use `s`, `m`, or `l` for your compiled model. This example deploys SDDF-S.

```bash
bash recipes/deploy_board.sh user@rdk-host s
```

If you built all three sizes, deploy them in order.

```bash
bash recipes/deploy_board.sh user@rdk-host s &&
bash recipes/deploy_board.sh user@rdk-host m &&
bash recipes/deploy_board.sh user@rdk-host l
```

The script installs the board-side code in `~/sddf-rdkx5/` under that SSH account and copies each BIN into the same `models/` directory. You can start the web demo as soon as one model is deployed.

## 3. Start the service on the RDK X5

SSH into the board with the same account and start the web service **in the RDK terminal**.

```bash
cd ~/sddf-rdkx5
python3 web/server.py
```

Keep the service running. Open another terminal **on your development machine** and start SSH port forwarding.

```bash
ssh -N -L 8765:127.0.0.1:8765 user@rdk-host
```

Open the [detection demo](http://127.0.0.1:8765/), choose a deployed model size, and upload an image or video. The service reads the available BINs at startup. Restart it after adding a BIN to make that model available in the demo. You can also check the service from your development machine.

```bash
curl -fsS http://127.0.0.1:8765/api/health
```

The response should show `status` as `ready`. The `s`, `m`, and `l` entries under `models` correspond to SDDF-S, SDDF-M, and SDDF-L.

## 📚 Further reading

The [original implementation and checksums](reference/README.md) cover the board-side benchmarks, the FP32 baseline, the three quantization configurations, and the stress-test scripts.

- For HTTP API inference, FPS testing, or configuring a persistent service, see [RDK deployment and checks](docs/rdk.md). The speed script uses the same image to measure board throughput with 1 and 8 workers.
- To compare with DOSOD, YOLO-World, or standard YOLO models, see the [baseline setup](docs/baselines.md). DOSOD and YOLO-World can use the same 87 OVCOD-D prompts. YOLO-World also accepts custom classes when its text encoder is configured.

The scripts and linked releases provide the original weights, full dataset images, and vendor toolchain. The repository code follows SDDF's [GPL-3.0 license](LICENSE). External assets follow their own license terms.
