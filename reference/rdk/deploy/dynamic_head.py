"""CPU implementation of SDDF specificity fusion and SF-GLU for the BPU split."""
import numpy as np

from vision_io import sigmoid


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


class DynamicLevel:
    def __init__(self, bank, stride):
        def tensor(name):
            return bank[f"{name}_{stride}"]
        self.w = tensor("prototypes")
        self.mask = tensor("mask").astype(bool)
        self.gram = self.w @ self.w.transpose(0, 2, 1)
        self.flat = np.ascontiguousarray(self.w.reshape(-1, self.w.shape[-1]))
        self.tau = tensor("tau")
        self.scale = tensor("scale")
        self.bias = tensor("bias")
        self.gate_w = tensor("gate_w")
        self.gate_b = tensor("gate_b")
        self.d_temp = tensor("d_temp")

    def __call__(self, feature, embedding, global_image):
        _, height, width, _ = embedding.shape
        num_classes, num_prototypes, channels = self.w.shape
        vectors = normalize(embedding.reshape(-1, channels))
        global_embedding = normalize(normalize(global_image.reshape(1, channels)))
        global_sim = (global_embedding @ self.flat.T).reshape(num_classes, num_prototypes)
        logits = np.empty((height * width, num_classes), dtype=np.float32)

        for start in range(0, len(vectors), 256):
            end = min(start + 256, len(vectors))
            sim = (vectors[start:end] @ self.flat.T).reshape(-1, num_classes, num_prototypes)
            attn = (sim - global_sim) * self.tau
            attn[:, ~self.mask] = -np.inf
            attn -= attn.max(axis=-1, keepdims=True)
            np.exp(attn, out=attn)
            attn /= attn.sum(axis=-1, keepdims=True)

            # ||aP||^2 = a(PP^T)a^T. Avoid materializing (position, class, channel).
            projection = np.einsum("nck,ckl->ncl", attn, self.gram)
            norm_sq = (projection * attn).sum(axis=-1)
            score = (attn * sim).sum(axis=-1) / np.sqrt(np.maximum(norm_sq, 1e-12))
            logits[start:end] = score * self.scale + self.bias
        logits = logits.reshape(1, height, width, num_classes)

        saliency = sigmoid(logits.max(axis=-1, keepdims=True))
        anchor_y, anchor_x = divmod(int(saliency.argmax()), width)
        y, x = np.ogrid[:height, :width]
        distance = np.sqrt(((y - anchor_y) ** 2 + (x - anchor_x) ** 2).astype(np.float32))
        gate = saliency * self.gate_w + self.gate_b
        gate /= sigmoid(self.d_temp * distance)[None, :, :, None]
        return logits, feature * (1.0 + sigmoid(gate))
