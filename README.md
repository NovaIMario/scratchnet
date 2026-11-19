# Scratchnet

**A convolutional neural network written from scratch in NumPy, with no PyTorch, TensorFlow or scikit-learn. It is trained on MNIST and runs live in the browser.**

**▶ Live demo: https://novaimario.github.io/scratchnet/**

Draw a digit and the page shows the prediction, the probability for each digit, the 28×28 image the network actually sees, and the activations of all 24 convolution filters as you draw. It also shows the training curves, a confusion matrix of the test-set mistakes, and the 48 test images the network got wrong with the most confidence.

## Results

| | |
| --- | --- |
| Test accuracy (10,000 unseen images) | **99.14%** (86 mistakes) |
| Parameters | 103,018 |
| Training | 8 epochs, 7 minutes on a laptop CPU |

## What is implemented by hand

| Piece | Where | How |
| --- | --- | --- |
| Convolution | `scratchnet/layers.py` `Conv2D` | im2col through `sliding_window_view`, so a layer's forward pass is one `cols @ W` matrix multiply. The backward pass is one multiply for the weight gradient, one for the patch gradients, then col2im to add the patch gradients back into place. |
| Max pooling | `MaxPool2` | Uses `argmax` per 2×2 window. The gradient is routed back with `put_along_axis`. |
| Dense, ReLU, dropout, flatten | `layers.py` | Inverted dropout, active only during training |
| Softmax cross-entropy | `cross_entropy` | Numerically stable softmax, with the combined gradient `p − onehot` |
| AdamW | `scratchnet/model.py` | Bias-corrected moments and decoupled weight decay, with a linear warm-up then a cosine learning-rate schedule |
| Data augmentation | `scratchnet/data.py` | Random rotation (±12°), scaling (0.88–1.12×) and shifts (±2.5 px) using a bilinear inverse warp written in NumPy |
| Browser inference | `web/js/net.js` | The same forward pass in about 100 lines of JavaScript, using base64 float32 weights |

## How I know the gradients are right

`tests/test_gradients.py` compares every backward pass with central finite differences in float64:

- Conv2D, MaxPool2, Dense, ReLU, Flatten and cross-entropy each agree to a relative error below **10⁻⁶**.
- The whole network agrees from the loss back to the first convolution's weights.
- The im2col convolution matches a direct nested-loop convolution.
- A smoke test checks that the network can memorise a small batch.

## A performance gotcha

My first training run took more than 12 minutes without finishing an epoch. After the fix, an epoch takes 50 seconds. The cause turned out to be OpenBLAS threading, not my code. The weight gradient of the second convolution is a long, thin product (16 × 25,088 times 25,088 × 72), and with multi-threaded BLAS it took 400–600 ms instead of 2 ms. Pinning BLAS to one thread in `train.py` fixed it.

## Matching MNIST in the browser

MNIST digits were size-normalised to fit a 20×20 box and then centred by their centre of mass in a 28×28 frame. The demo processes your drawing the same way: it crops to the ink, scales the longer side to 20 px with smoothing, and shifts the image so its centre of mass is at the centre. The random distortions during training make the network tolerant of what's left over.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q          # gradient checks
python train.py              # downloads MNIST, trains, writes web/model.json
cd web && python -m http.server   # open http://localhost:8000
```

Validation uses 5,000 images held out from the training set. The test set is evaluated only once, after training.
