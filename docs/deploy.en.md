# Run SDDF on the RDK X5

**English** · [简体中文](deploy.md) &nbsp; · &nbsp; [Overview](../README.md) / [Training to deployment](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.md)

If you just finished [training SDDF](https://github.com/Zh1fen/SDDF#training-and-evaluation), start by [compiling your checkpoint](#compile-a-trained-checkpoint). If you want to try detection on the board right away, use the release package below.

Run the commands from your computer's Linux terminal. On Windows, use Ubuntu in WSL 2. First check that you can reach the RDK X5 over SSH.

## Run the prebuilt BINs

1. [Download the release ZIP](https://github.com/Zh1fen/SDDF-RDKX5/releases/latest/download/sddf-rdkx5-release.zip), extract it, and enter the directory containing `recipes/` and `models/`.
2. Set `BOARD` to the username and address you normally use to SSH into the board, then deploy the models.

   ```bash
   BOARD=user@192.168.1.50
   bash recipes/deploy_board.sh "$BOARD" all
   ```

   This copies the web demo, five sample images, and all nine BINs to `~/sddf-rdkx5/` on the board.

3. Start the web service on the board and forward it to your computer from the same terminal.

   ```bash
   ssh -t -L 8765:127.0.0.1:8765 "$BOARD" "cd ~/sddf-rdkx5 && python3 web/server.py"
   ```

   Open the [detection demo](http://127.0.0.1:8765/), select SDDF-S, and try the owl or butterfly sample. Once you see a detection box, try uploading your own image. Press **Ctrl+C** in the terminal when you're done.

The package contains mixed-precision, INT8, and INT16-priority builds for SDDF-S/M/L. Start with mixed precision. For AP and FPS comparisons, see `models/metrics.csv` in the release.

**Video inference** Drop an MP4 or WebM into the preview and click **开始检测** (Start detection). The browser sends sampled frames to the board. FPS is based on the last 15 model calls. Click one of the four field clips under **实拍视频** to try the selected model without uploading a file.

**Live detection** · Open the [forwarded page](http://127.0.0.1:8765/), choose **电脑摄像头** (computer) or **RDK 摄像头** (board), then click **开启摄像头并检测**. [Camera setup in Chinese](rdk.md#摄像头实时检测)

## Compile a trained checkpoint

After [training in the SDDF repository](https://github.com/Zh1fen/SDDF#training-and-evaluation), pick a `.pth` checkpoint from `work_dirs/`, such as the one with the highest validation AP. Copy it to your development machine. The CPU is sufficient for compilation. Docker runs on the development machine and RDK OS provides the board's runtime.

This example uses SDDF-S. Replace the last argument with the path to your checkpoint.

If you already have the SDDF training checkout, run `git submodule update --init deployment/rdkx5` from its root and enter `deployment/rdkx5/`. Start at `bash recipes/prepare.sh` below. For a standalone deployment checkout, run the entire block.

```bash
git clone https://github.com/Zh1fen/SDDF-RDKX5.git
cd SDDF-RDKX5
bash recipes/prepare.sh
bash recipes/sddf/build.sh s ~/weights/my-sddf-s.pth
```

The script exports the PyTorch model to ONNX, calibrates it on 48 OVCOD-D training images, and uses the official OpenExplorer toolchain to compile the BIN. You can find the outputs in `build/sddf-s/`.

| File | What it contains |
| --- | --- |
| `sddf-s-sf-glu-bpu.onnx` | ONNX model passed to the quantization compiler |
| `output/sddf-s-sf-glu-bpu.bin` | BIN for inference on the RDK X5 |
| `build.log` | Export, calibration, and compilation logs |

For SDDF-M or SDDF-L, use the matching checkpoint and replace `s` with `m` or `l`. To build from the released SDDF-S checkpoint, run `bash recipes/sddf/build.sh s` and the script downloads it for you. For Docker setup and toolchain details, see the [build guide](build.md).

To compare all three profiles, append `--precision all` to the build command. The INT8 and INT16-priority BINs go in `int8/output/` and `int16/output/` under the same build directory. Use `bash recipes/deploy_board.sh --precision all "$BOARD" s` to send all three to the board.

## Deploy the compiled BIN

Run these commands in the same directory after compilation. Replace the first line with your board's SSH address. For SDDF-M or SDDF-L, select the matching size in the deployment command.

```bash
BOARD=user@192.168.1.50
bash recipes/deploy_board.sh "$BOARD" s
ssh -t -L 8765:127.0.0.1:8765 "$BOARD" "cd ~/sddf-rdkx5 && python3 web/server.py"
```

Open the [detection demo](http://127.0.0.1:8765/), select the size you just deployed, and try an image. See the [board API documentation](rdk.md) for HTTP inference.

## Measure AP and FPS

Press `Ctrl+C` to stop the web service. Check that both machines have `rsync` installed. From the deployment checkout on your computer, use the same `BOARD` as above. For a prebuilt BIN, run `bash recipes/prepare.sh` first.

```bash
bash recipes/sddf/evaluate.sh "$BOARD" s
```

The board runs detection on all 4,354 OVCOD-D test images and records throughput with 1 and 8 workers. Your development machine calculates AP and saves the results to `results/evaluation/s/run-*/metrics.json`. To evaluate a specific INT8 or INT16-priority BIN from the release, pass its path as the last argument. [Benchmark setup and results](benchmark.md)
