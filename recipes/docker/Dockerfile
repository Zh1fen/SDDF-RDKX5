ARG OPENEXPLORER_IMAGE=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8
FROM ${OPENEXPLORER_IMAGE}

ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG MMCV_WHEEL_LINKS=https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html

RUN python3.10 -m venv /opt/sddf-export

RUN /opt/sddf-export/bin/python -m pip install --no-cache-dir --timeout 60 \
    --index-url "$PYTORCH_INDEX_URL" --extra-index-url https://pypi.org/simple \
    torch==2.1.2+cpu torchvision==0.16.2+cpu

RUN /opt/sddf-export/bin/python -m pip install --no-cache-dir --timeout 60 \
    --only-binary=mmcv --find-links "$MMCV_WHEEL_LINKS" mmcv==2.1.0

COPY recipes/requirements-export.txt /tmp/sddf-requirements.txt
RUN /opt/sddf-export/bin/python -m pip install --no-cache-dir --timeout 60 -r /tmp/sddf-requirements.txt \
    && sed -i 's/mmcv_version < digit_version(mmcv_maximum_version)/mmcv_version <= digit_version(mmcv_maximum_version)/' \
        /opt/sddf-export/lib/python3.10/site-packages/mmyolo/__init__.py \
    && /opt/sddf-export/bin/python -c 'import torch, cv2, mmcv.ops, mmyolo, onnx, onnxruntime, transformers'

RUN hb_mapper --help >/dev/null

WORKDIR /workspace
