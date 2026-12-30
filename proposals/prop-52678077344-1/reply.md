```hypothesis
Family: statmlp (statistical-feature MLP). Compute 8 robust statistics from each 64-sample window (mean, std, min, max, max/mean absolute 1st and 2nd differences), normalize them, then classify with a tiny MLP (16 ReLU hidden units). These features directly capture the injected anomalies (spikes, level shifts, frequency changes) with almost no inference overhead. If dev accuracy does not beat label-linear (~0.97) or instruction count exceeds ~10k/item, the design fails.
```

```python
"""statmlp: statistical features + small MLP for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Features: 8 stats per window. MLP: 8 -> 16 ReLU -> 2 softmax. Adam, L2.
Weights format (little-endian):
  int32 magic=0x53544D4C, int32 F=8, int32 H=16, int32 C=2
  float32 feat_mean[F], feat_std[F]
  float32 W1[F*H], b1[H], W2[H*C], b2[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, H, C = 8, 16, 2
MAGIC = 0x53544D4C  # "STML"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8[64]
    x = x.astype(np.float32)
    mean = x.mean()
    std = x.std()
    maxv = x.max()
    minv = x.min()
    diff1 = np.diff(x)
    abs1 = np.abs(diff1)
    max_abs1 = abs1.max()
    mean_abs1 = abs1.mean()
    diff2 = np.diff(diff1)
    abs2 = np.abs(diff2)
    max_abs2 = abs2.max()
    mean_abs2 = abs2.mean()
    return np.array([mean, std, maxv, minv, max_abs1, mean_abs1, max_abs2, mean_abs2], dtype=np.float32)

def softmax_grad(logits, y):
    # logits: (B, C), y: (B,) int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    feats = np.stack([compute_features(X_bytes[i]) for i in range(n)])
    # Normalize
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std

    # Split last 20% for validation (file order)
    val_start = int(n * 0.8)
    train_feats, val_feats = feats_norm[:val_start], feats_norm[val_start:]
    train_y, val_y = y[:val_start], y[val_start:]

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / F), (F, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Xavier for output
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_params = None
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(len(train_feats))
        for s in range(0, len(train_feats), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = train_feats[idx], train_y[idx]
            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Backward
            g = softmax_grad(logits, yb)  # (B, C)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = xb.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validate
        h_val = val_feats @ W1 + b1
        h_val = np.maximum(h_val, 0)
        logits_val = h_val @ W2 + b2
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on all data with best hyperparameters? We'll just use the best params from validation.
    # But we should train on all data. Since we already have best_params from validation, we can do a few more epochs on all data.
    # For simplicity, we'll just use the best_params and then do a few epochs on full data.
    if best_params is not None:
        params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = feats_norm[idx], y[idx]
            h = xb @ params[0] + params[1]
            h_relu = np.maximum(h, 0)
            logits = h_relu @ params[2] + params[3]
            g = softmax_grad(logits, yb)
            grad_W2 = h_relu.T @ g + L2 * params[2]
            grad_b2 = g.sum(axis=0)
            gh = g @ params[2].T
            gh[h <= 0] = 0
            grad_W1 = xb.T @ gh + L2 * params[0]
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2 = params
    # Pack weights
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* statmlp inference: ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   int32 magic=0x53544D4C, int32 F=8, int32 H=16, int32 C=2
 *   float32 feat_mean[F], feat_std[F]
 *   float32 W1[F*H], b1[H], W2[H*C], b2[C]
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 8 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L*(F + F + F*H + H + H*C + C);
    if (nw != expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + F*H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], hidden[16], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v*v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2/64.0f - mean*mean);
        if (std < 1e-6f) std = 1.0f;

        // First differences
        float max_abs1 = 0.0f, sum_abs1 = 0.0f;
        float diff1[63];
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            diff1[j] = d;
            float ad = fabsf(d);
            if (ad > max_abs1) max_abs1 = ad;
            sum_abs1 += ad;
        }
        float mean_abs1 = sum_abs1 / 63.0f;

        // Second differences
        float max_abs2 = 0.0f, sum_abs2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j+1] - diff1[j];
            float ad = fabsf(d);
            if (ad > max_abs2) max_abs2 = ad;
            sum_abs2 += ad;
        }
        float mean_abs2 = sum_abs2 / 62.0f;

        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
        feat[4] = max_abs1; feat[5] = mean_abs1; feat[6] = max_abs2; feat[7] = mean_abs2;

        // Normalize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Hidden layer: ReLU(feat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) {
                acc += feat[f] * W1[f*H + h];
            }
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) {
                acc += hidden[h] * W2[h*C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```