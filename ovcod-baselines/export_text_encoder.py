"""Export the YOLO-World prompt encoder for ONNX Runtime on the RDK X5."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn.functional import normalize
from transformers import AutoTokenizer, CLIPTextModelWithProjection

WORK = Path(__file__).resolve().parent


class TextEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return normalize(self.model(input_ids, attention_mask).text_embeds, dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    clip = WORK / "clip"
    torch.set_num_threads(4)
    model = TextEncoder(CLIPTextModelWithProjection.from_pretrained(clip, local_files_only=True)).eval()
    tokenizer = AutoTokenizer.from_pretrained(clip, local_files_only=True)
    prompts = json.loads((WORK / "yolo-world-official-embeddings.json").read_text())
    names = list(prompts)
    tokens = tokenizer(names[:2], padding="max_length", max_length=77, return_tensors="pt")
    output = args.output / "clip-text.onnx"
    inputs = ("input_ids", "attention_mask")
    torch.onnx.export(
        model, tuple(tokens[name] for name in inputs), str(output), opset_version=17,
        input_names=list(inputs), output_names=["embeddings"],
        dynamic_axes={name: {0: "batch"} for name in (*inputs, "embeddings")},
    )

    fast = Tokenizer.from_file(str(clip / "tokenizer.json"))
    fast.enable_padding(length=77, pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token)
    fast.save(str(args.output / "tokenizer.json"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    runtime = ort.InferenceSession(str(output), sess_options=opts, providers=["CPUExecutionProvider"])
    similarities = []
    for offset in range(0, len(names), 16):
        batch = names[offset:offset + 16]
        encodings = fast.encode_batch(batch)
        ids = np.asarray([entry.ids for entry in encodings], dtype=np.int64)
        mask = np.asarray([entry.attention_mask for entry in encodings], dtype=np.int64)
        ref_tokens = tokenizer(batch, padding="max_length", max_length=77, return_tensors="np")
        np.testing.assert_array_equal(ids, ref_tokens["input_ids"])
        np.testing.assert_array_equal(mask, ref_tokens["attention_mask"])
        encoded, = runtime.run(None, dict(zip(inputs, (ids, mask))))
        reference = np.asarray([prompts[name] for name in batch], dtype=np.float32).reshape(len(batch), -1)
        reference /= np.linalg.norm(reference, axis=1, keepdims=True)
        similarities.extend((encoded * reference).sum(axis=1))
    assert min(similarities) > .999, min(similarities)
    print(f"Verified {len(similarities)} official reference vectors, minimum cosine {min(similarities):.7f}")


if __name__ == "__main__":
    main()
