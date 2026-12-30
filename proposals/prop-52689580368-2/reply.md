```hypothesis
Family: tinycnn — a minimal 1D CNN (8 filters, kernel 5, ReLU, global max-pool, linear) 
trained on per-position z-scored inputs. Max-pooling isolates localized anomalies (spikes, 
level shifts, frequency changes) in 64-sample quantized sinusoids. The model has only 
~194 float32 weights (796 bytes), so inference is fast. If dev accuracy ≤ 0.98, the 
architecture is too constrained; if it fails to reproduce, the numpy CNN backprop has a bug.
```
```python
import json, math, struct, sys
import numpy as np

F = 8
K = 5
LR = 1e-3
BATCH = 64
EPOCHS = 100
SEED = 1
CLASS_WEIGHT = 10.0
PADDING = K // 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    split_idx = int(n * 0.8)
    X_train, X_tune = X_bytes[:split_idx], X_bytes[split_idx:]
    y_train, y_tune = y[:split_idx], y[split_idx:]

    X_train_f = X_train.astype(np.float32)
    mean = X_train_f.mean(axis=0)
    std = X_train_f.std(axis=0)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)
    X_tune_n = normalize(X_tune)

    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    cw = np.array([1.0, CLASS_WEIGHT], np.float32)

    def forward(X_pad):
        B = X_pad.shape[0]
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += X_pad[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        h = np.maximum(conv_out, 0)
        pool = h.max(axis=1)
        logits = pool @ fc_w + fc_b
        return logits, pool, h, conv_out

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        grad = probs.copy()
        grad[np.arange(B), yb] -= 1.0
        grad *= cw[yb][:, None]
        grad /= B
        return grad

    def predict(X):
        X_pad = np.pad(X, ((0,0), (PADDING, PADDING)), mode='constant')
        logits, _, _, _ = forward(X_pad)
        return logits.argmax(axis=1)

    best_tune_acc = 0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train_n))
        for s in range(0, len(X_train_n), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train_n[idx], y_train[idx]
            B = len(idx)

            Xb_pad = np.pad(Xb, ((0,0), (PADDING, PADDING)), mode='constant')
            logits, pool, h, conv_out = forward(Xb_pad)
            dlogits = loss_grad(logits, yb)

            dfc_w = pool.T @ dlogits
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T

            dh = np.zeros_like(h)
            for b in range(B):
                for f in range(F):
                    max_pos = np.argmax(h[b, :, f])
                    dh[b, max_pos, f] = dpool[b, f]

            dconv_out = dh * (conv_out > 0)

            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    dconv_w[f, k] = np.sum(Xb_pad[:, k:k+d] * dconv_out[:, :, f])
                dconv_b[f] = np.sum(dconv_out[:, :, f])

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 -