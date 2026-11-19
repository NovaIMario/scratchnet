"""Train the CNN on MNIST and export everything the web demo needs to web/model.json.

    python train.py              # 8 epochs on a laptop CPU
    python train.py --epochs 1   # quick run
"""

from __future__ import annotations

import os

# The matrices here are long and thin (e.g. 16 x 25,088 times 25,088 x 72). Multi-threaded
# OpenBLAS handles that shape badly: with one thread, training was more than 10 times faster.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np

from scratchnet.data import augment, load_mnist, to_input
from scratchnet.layers import cross_entropy
from scratchnet.model import AdamW, build_cnn, cosine_lr, export_weights


def evaluate(model, x, y):
    p = model.predict_proba(x)
    pred = p.argmax(1)
    loss = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
    return loss, float((pred == y).mean()), pred, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("web/model.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    d = load_mnist()
    x_all, y_all = to_input(d["x_train"]), d["y_train"].astype(np.int64)
    # Hold out 5,000 training images for validation. The test set is used once, at the end.
    perm = rng.permutation(len(x_all))
    val_idx, tr_idx = perm[:5000], perm[5000:]
    x_tr, y_tr, x_val, y_val = x_all[tr_idx], y_all[tr_idx], x_all[val_idx], y_all[val_idx]
    x_te, y_te = to_input(d["x_test"]), d["y_test"].astype(np.int64)

    model = build_cnn(args.seed)
    opt = AdamW(model, lr=args.lr)
    steps_per_epoch = len(x_tr) // args.batch
    total = steps_per_epoch * args.epochs
    print(f"{model.count_params():,} parameters, {total:,} steps", flush=True)

    history = []
    step = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(x_tr))
        run_loss, run_acc, seen = 0.0, 0.0, 0
        for b in range(steps_per_epoch):
            idx = order[b * args.batch:(b + 1) * args.batch]
            xb = augment(x_tr[idx], rng)
            yb = y_tr[idx]
            opt.lr = cosine_lr(step, total, args.lr)
            logits = model.forward(xb, train=True)
            loss, grad = cross_entropy(logits, yb)
            model.backward(grad)
            opt.step()
            step += 1
            run_loss += loss * len(idx)
            run_acc += float((logits.argmax(1) == yb).sum())
            seen += len(idx)
        val_loss, val_acc, _, _ = evaluate(model, x_val, y_val)
        history.append({"epoch": epoch, "train_loss": run_loss / seen, "train_acc": run_acc / seen,
                        "val_loss": val_loss, "val_acc": val_acc, "seconds": round(time.time() - started, 1)})
        print(f"epoch {epoch}: train loss {run_loss / seen:.4f} acc {run_acc / seen:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - started:.0f}s", flush=True)

    test_loss, test_acc, pred, prob = evaluate(model, x_te, y_te)
    print(f"test accuracy {test_acc:.4f} ({int((pred != y_te).sum())} mistakes out of {len(y_te):,})")

    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (y_te, pred), 1)
    # The mistakes the model was most sure about are the most interesting ones to look at.
    wrong = np.flatnonzero(pred != y_te)
    wrong = wrong[np.argsort(-prob[wrong, pred[wrong]])][:48]
    mistakes = [{"label": int(y_te[i]), "pred": int(pred[i]), "conf": round(float(prob[i, pred[i]]), 3),
                 "img": base64.b64encode(d["x_test"][i].tobytes()).decode()} for i in wrong]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "layers": export_weights(model),
        "params": model.count_params(),
        "history": history,
        "test": {"accuracy": test_acc, "loss": test_loss, "n": len(y_te), "confusion": confusion.tolist()},
        "mistakes": mistakes,
        "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "seed": args.seed},
    }))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
