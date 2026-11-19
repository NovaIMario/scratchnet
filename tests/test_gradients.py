"""Numerical gradient checks: every hand-written backward pass must match finite differences."""

import numpy as np

from scratchnet.data import augment
from scratchnet.layers import Conv2D, Dense, Flatten, MaxPool2, ReLU, cross_entropy, softmax
from scratchnet.model import AdamW, build_cnn


def numeric_grad(f, x, eps=1e-3):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def rel_err(a, b):
    return np.abs(a - b).max() / max(1e-8, np.abs(a).max() + np.abs(b).max())


def check_layer(layer, x, tol=1e-6):
    """Compare analytic and numeric gradients of sum(out * R) for a fixed random R, in float64."""
    x = x.astype(np.float64)
    for k in layer.params:
        layer.params[k] = layer.params[k].astype(np.float64)
    R = np.random.default_rng(1).standard_normal(layer.forward(x, train=True).shape)

    def loss():
        return float((layer.forward(x, train=True) * R).sum())

    layer.forward(x, train=True)
    dx = layer.backward(R)
    assert rel_err(dx, numeric_grad(loss, x)) < tol
    for k, p in layer.params.items():
        layer.forward(x, train=True)
        layer.backward(R)
        assert rel_err(layer.grads[k], numeric_grad(loss, p)) < tol, k


rng = np.random.default_rng(0)


def test_conv_gradients():
    check_layer(Conv2D(2, 3, 3, rng), rng.standard_normal((2, 2, 5, 6)))


def test_conv_matches_direct_convolution():
    conv = Conv2D(2, 3, 3, rng)
    x = rng.standard_normal((1, 2, 4, 4)).astype(np.float32)
    out = conv.forward(x)
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    W, b = conv.params["W"], conv.params["b"]
    for o in range(3):
        for i in range(4):
            for j in range(4):
                assert np.isclose(out[0, o, i, j], (xp[0, :, i:i + 3, j:j + 3] * W[o]).sum() + b[o], atol=1e-5)


def test_maxpool_gradients():
    # Distinct, well-separated values so each window's max is unique (finite differences need that).
    x = rng.permutation(2 * 3 * 4 * 6).reshape(2, 3, 4, 6).astype(np.float64)
    check_layer(MaxPool2(), x)


def test_dense_relu_flatten_gradients():
    check_layer(Dense(6, 4, rng), rng.standard_normal((3, 6)))
    x = rng.standard_normal((3, 7))
    x[np.abs(x) < 0.01] = 0.5  # keep away from the kink at 0
    check_layer(ReLU(), x)
    check_layer(Flatten(), rng.standard_normal((2, 3, 2, 2)))


def test_cross_entropy_gradient():
    logits = rng.standard_normal((4, 10))
    y = np.array([1, 0, 9, 3])
    _, g = cross_entropy(logits.copy(), y)
    num = numeric_grad(lambda: cross_entropy(logits.copy(), y)[0], logits)
    assert rel_err(g, num) < 1e-6
    assert np.allclose(softmax(logits).sum(axis=1), 1)


def test_whole_network_gradient():
    net = build_cnn(seed=3)
    net.layers = [layer for layer in net.layers if type(layer).__name__ != "Dropout"]
    for layer in net.layers:
        for k in layer.params:
            layer.params[k] = layer.params[k].astype(np.float64)
    x = rng.standard_normal((2, 1, 28, 28))
    y = np.array([3, 7])
    _, g = cross_entropy(net.forward(x), y)
    net.backward(g)
    conv1 = net.layers[0]
    analytic = conv1.grads["W"].copy()
    numeric = numeric_grad(lambda: cross_entropy(net.forward(x), y)[0], conv1.params["W"], eps=1e-5)
    assert rel_err(analytic, numeric) < 1e-5


def test_training_reduces_loss():
    net = build_cnn(seed=1)
    opt = AdamW(net, lr=3e-3)
    x = rng.random((32, 1, 28, 28)).astype(np.float32)
    y = rng.integers(0, 10, 32)
    first = None
    for _ in range(40):
        loss, g = cross_entropy(net.forward(x, train=True), y)
        first = first or loss
        net.backward(g)
        opt.step()
    assert loss < first * 0.3  # it can memorise a small batch


def test_augment_preserves_shape_and_mass():
    x = np.zeros((4, 1, 28, 28), dtype=np.float32)
    x[:, 0, 10:18, 12:16] = 1
    a = augment(x, np.random.default_rng(0))
    assert a.shape == x.shape
    assert np.all(np.abs(a.sum(axis=(1, 2, 3)) / x.sum(axis=(1, 2, 3)) - 1) < 0.35)
