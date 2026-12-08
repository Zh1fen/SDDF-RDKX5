"""CPU text encoding for the YOLO-World BIN on the RDK."""
from functools import lru_cache
from pathlib import Path
import re
import sys

import numpy as np

ASSETS = Path(__file__).resolve().with_name("text-encoder")
MAX_PROMPTS = 32
MAX_PROMPT_LENGTH = 96


def available():
    return (ASSETS / "clip-text.onnx").is_file() and (ASSETS / "tokenizer.json").is_file()


def parse_prompts(value):
    if len(value) > MAX_PROMPTS * (MAX_PROMPT_LENGTH + 1):
        raise ValueError("提示词列表过长。")
    prompts = tuple(dict.fromkeys(part.strip() for part in re.split(r"[,，\r\n]+", value) if part.strip()))
    if not 1 <= len(prompts) <= MAX_PROMPTS:
        raise ValueError(f"请输入 1–{MAX_PROMPTS} 个提示词。")
    if any(len(prompt) > MAX_PROMPT_LENGTH or not prompt.isprintable() for prompt in prompts):
        raise ValueError(f"每个提示词最多 {MAX_PROMPT_LENGTH} 个可打印字符。")
    return prompts


class PromptEncoder:
    def __init__(self):
        deps = ASSETS / "deps"
        if deps.is_dir():
            sys.path.append(str(deps))
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(ASSETS / "clip-text.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    @lru_cache(maxsize=64)
    def encode(self, prompts):
        entries = self.tokenizer.encode_batch(list(prompts))
        if any(len(entry.ids) != 77 for entry in entries):
            raise ValueError("有提示词超过文本编码器的 77 token 上限，请缩短后重试。")
        vectors, = self.session.run(None, {
            "input_ids": np.asarray([entry.ids for entry in entries], dtype=np.int64),
            "attention_mask": np.asarray([entry.attention_mask for entry in entries], dtype=np.int64),
        })
        return vectors
