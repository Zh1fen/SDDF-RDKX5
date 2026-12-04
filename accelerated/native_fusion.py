"""Bind the SDDF prototype fusion kernel built for the RDK X5."""
import ctypes

import numpy as np


class NativeFusion:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library.resolve()))
        self.fuse = self.library.sddf_fuse
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        self.fuse.argtypes = [
            f32, f32, f32, u8, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, f32,
        ]
        self.fuse.restype = None
        self.gate = getattr(self.library, "sddf_gate", None)
        if self.gate is not None:
            self.gate.argtypes = [f32, f32, f32, f32, f32, ctypes.c_int, ctypes.c_int, f32]
            self.gate.restype = None

    def __call__(self, similarity, global_sim, level):
        positions, classes, prototypes = similarity.shape
        if prototypes != 10 or not level.mask.any(axis=-1).all():
            raise ValueError("Expected 10 prototype slots and at least one active prototype per class")
        logits = np.empty((positions, classes), dtype=np.float32)
        self.fuse(
            similarity, np.ascontiguousarray(global_sim), np.ascontiguousarray(level.gram),
            np.ascontiguousarray(level.mask, dtype=np.uint8), positions, classes,
            level.tau.item(), level.scale.item(), level.bias.item(), logits,
        )
        return logits

    def gate_feature(self, feature, saliency, decay, level):
        if feature.shape[-1] % 4:
            raise ValueError("Expected gate channels to be divisible by four")
        feature = np.ascontiguousarray(feature)
        output = np.empty_like(feature)
        self.gate(feature, np.ascontiguousarray(saliency), np.ascontiguousarray(decay),
                  np.ascontiguousarray(level.gate_w), np.ascontiguousarray(level.gate_b),
                  saliency.size, feature.shape[-1], output)
        return output
