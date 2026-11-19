"""The network, the optimiser and checkpoint export."""

from __future__ import annotations

import base64
import math

import numpy as np

from .layers import Conv2D, Dense, Dropout, Flatten, Layer, MaxPool2, ReLU, softmax


class Sequential:
    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, x: np.ndarray, train: bool = False) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def parameters(self):
        for i, layer in enumerate(self.layers):
            for name in layer.params:
                yield f"{i}.{name}", layer, name

    def predict_proba(self, x: np.ndarray, batch: int = 1000) -> np.ndarray:
        return np.concatenate([softmax(self.forward(x[i:i + batch])) for i in range(0, len(x), batch)])

    def count_params(self) -> int:
        return sum(layer.params[name].size for _, layer, name in self.parameters())


def build_cnn(seed: int = 0) -> Sequential:
    """conv(8) -> pool -> conv(16) -> pool -> dense(128) -> dense(10). About 103,000 parameters."""
    rng = np.random.default_rng(seed)
    return Sequential([
        Conv2D(1, 8, 3, rng), ReLU(), MaxPool2(),       # 28x28x1 -> 14x14x8
        Conv2D(8, 16, 3, rng), ReLU(), MaxPool2(),      # -> 7x7x16
        Flatten(),                                      # -> 784
        Dense(784, 128, rng), ReLU(), Dropout(0.25, rng),
        Dense(128, 10, rng),
    ])


class AdamW:
    """Adam with decoupled weight decay (applied to weights, not biases)."""

    def __init__(self, model: Sequential, lr: float = 2e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 1e-4):
        self.model, self.lr, self.betas, self.eps, self.wd = model, lr, betas, eps, weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(layer.params[n]) for k, layer, n in model.parameters()}
        self.v = {k: np.zeros_like(layer.params[n]) for k, layer, n in model.parameters()}

    def step(self) -> None:
        self.t += 1
        b1, b2 = self.betas
        for key, layer, name in self.model.parameters():
            p, g = layer.params[name], layer.grads[name]
            self.m[key] = b1 * self.m[key] + (1 - b1) * g
            self.v[key] = b2 * self.v[key] + (1 - b2) * g * g
            mhat = self.m[key] / (1 - b1 ** self.t)
            vhat = self.v[key] / (1 - b2 ** self.t)
            if name == "W":
                p -= self.lr * self.wd * p
            p -= (self.lr * mhat / (np.sqrt(vhat) + self.eps)).astype(p.dtype)


def cosine_lr(step: int, total: int, base: float, warmup: int = 200) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    return 0.5 * base * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def export_weights(model: Sequential) -> list[dict]:
    """Describe each layer for the browser, with parameters as base64 little-endian float32."""
    out = []
    for layer in model.layers:
        spec: dict = {"type": type(layer).__name__}
        for name, arr in layer.params.items():
            spec[name] = {"shape": list(arr.shape), "data": base64.b64encode(arr.astype("<f4").tobytes()).decode()}
        out.append(spec)
    return out
