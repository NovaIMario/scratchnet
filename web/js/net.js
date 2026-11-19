// Forward pass of the trained network in plain JavaScript, using the weights exported by train.py.
// Returns every intermediate activation so the page can show what each layer responds to.

function decode(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function loadNet(model) {
  return model.layers.map((l) => {
    const out = { type: l.type };
    if (l.W) { out.W = decode(l.W.data); out.Wshape = l.W.shape; out.b = decode(l.b.data); }
    return out;
  });
}

// 3x3 'same' convolution; input [C][H][W] flattened, weights [O][C][3][3].
function conv(x, C, H, W, layer) {
  const [O, , K] = layer.Wshape;
  const p = K >> 1;
  const out = new Float32Array(O * H * W);
  for (let o = 0; o < O; o++) {
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < W; j++) {
        let s = layer.b[o];
        for (let c = 0; c < C; c++) {
          for (let a = 0; a < K; a++) {
            const ii = i + a - p;
            if (ii < 0 || ii >= H) continue;
            for (let b = 0; b < K; b++) {
              const jj = j + b - p;
              if (jj < 0 || jj >= W) continue;
              s += x[(c * H + ii) * W + jj] * layer.W[((o * C + c) * K + a) * K + b];
            }
          }
        }
        out[(o * H + i) * W + j] = s;
      }
    }
  }
  return out;
}

function pool(x, C, H, W) {
  const h = H >> 1, w = W >> 1;
  const out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++) for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
    const at = (a, b) => x[(c * H + 2 * i + a) * W + 2 * j + b];
    out[(c * h + i) * w + j] = Math.max(at(0, 0), at(0, 1), at(1, 0), at(1, 1));
  }
  return out;
}

function dense(x, layer) {
  const [nIn, nOut] = layer.Wshape;
  const out = Float32Array.from(layer.b);
  for (let i = 0; i < nIn; i++) {
    const v = x[i];
    if (v === 0) continue;
    const row = i * nOut;
    for (let j = 0; j < nOut; j++) out[j] += v * layer.W[row + j];
  }
  return out;
}

const relu = (x) => x.map((v) => (v > 0 ? v : 0));

// input: Float32Array(784) in [0, 1], white digit on black like MNIST.
export function forward(net, input) {
  let x = input, C = 1, H = 28, W = 28;
  const maps = [];
  let logits = null;
  for (const layer of net) {
    switch (layer.type) {
      case 'Conv2D': x = conv(x, C, H, W, layer); C = layer.Wshape[0]; break;
      case 'ReLU': x = relu(x); if (H > 1 && logits === null && C > 1) maps.push({ data: x, C, H, W }); break;
      case 'MaxPool2': x = pool(x, C, H, W); H >>= 1; W >>= 1; break;
      case 'Flatten': H = 1; W = 1; C = x.length; break;
      case 'Dense': x = dense(x, layer); break;
      case 'Dropout': break;
    }
  }
  logits = x;
  const m = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - m));
  const s = e.reduce((a, v) => a + v, 0);
  return { probs: Array.from(e, (v) => v / s), maps };
}
