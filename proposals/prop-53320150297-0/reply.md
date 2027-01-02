```hypothesis
Family: anomlp (anomaly MLP on handcrafted features). The 64-sample quantized sinusoids have structured anomalies (spike, level shift, frequency change) that are poorly captured by per-position linear models. A small set of statistical features (mean, std, differences, autocorrelations) summarizes the window effectively. A tiny one-hidden-layer MLP on these features should exceed label-linear accuracy with far fewer instructions because feature extraction is O(64) and the MLP has only ~10*16 + 16*2 ≈ 192 multiply-adds. Failure would be dev accuracy ≤ label-linear (0.9695) or instruction count > 20k.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameter search space (tuned on last 20% of train)
H_CHOICES = [8, 16, 32]
L2_CHOICES = [1e-4, 1e-3, 1e-2]
SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 10), dtype=np.float32)
    x = X.astype(np.float32)
    # 1: mean
    f[:, 0] = x.mean(axis=1)
    # 2: std
    f[:, 1] = x.std(axis=1)
    # 3: max
    f[:, 2] = x.max(axis=1)
    # 4: min
    f[:, 3] = x.min(axis=1)
    # 5: range
    f[:, 4] = f[:, 2] - f[:, 3]
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 6: mean abs d1
    f[:, 5] = np.abs(d1).mean(axis=1)
    # 7: std d1
    f[:, 6] = d1.std(axis=1)
    # 8: max abs d1
    f[:, 7] = np.abs(d1).max(axis=1)
    # second differences
    d2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]  # (n, 62)
    # 9: mean abs d2
    f[:, 8] = np.abs(d2).mean(axis=1)
    # 10: autocorrelation at lag 1
    xc = x - x.mean(axis=1, keepdims=True)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-8
    f[:, 9] = num / den
    return f

def softmax_cross_entropy_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_mlp(F, H, C, X, y, l2, rng, epochs, batch):
    # init
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # forward
            h = np.maximum(xb @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_cross_entropy_grad(logits, yb)  # (batch, C)
            # backward
            gh = g @ W2.T
            gh[h == 0] = 0
            grads = [
                xb.T @ gh + l2 * W1,
                gh.sum(axis=0),
                h.T @ g + l2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # extract features
    F = 10
    X = extract_features(X_bytes)
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]
    # normalize features on training set
    f_mean = X_tr.mean(axis=0).astype(np.float32)
    f_std = X_tr.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    X_tr = (X_tr - f_mean) / f_std
    X_tune = (X_tune - f_mean) / f_std
    # hyperparameter search
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_H = None
    best_l2 = None
    for H in H_CHOICES:
        for l2 in L2_CHOICES:
            params = train_mlp(F, H, C, X_tr, y_tr, l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / split)), BATCH)
            # evaluate on tune
            W1, b1, W2, b2 = params
            h = np.maximum(X_tune @ W1 + b1, 0)
            logits = h @ W2 + b2
            pred = logits.argmax(axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_H = H
                best_l2 = l2
    # retrain on full data with best hyperparameters
    X_full = (X - f_mean) / f_std
    rng = np.random.default_rng(SEED)
    final_params = train_mlp(F, best_H, C, X_full, y, best_l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)), BATCH)
    # pack weights
    # magic: 0x414E4F4D ("ANOM")
    # int32: magic, F, H, C
    # float32: f_mean[F], f_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    W1, b1, W2, b2 = final_params
    out = struct.pack("<4i", 0x414E4F4D, F, best_H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10 || H <= 0 || H > 128) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std  = f_mean + F;
    const float *W1 = f_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[128], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);
        // first differences
        float sum_abs_d1 = 0.0f, sum_d1 = 0.0f, sum_d1_sq = 0.0f, max_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            float ad = fabsf(d);
            sum_abs_d1 += ad;
            sum_d1 += d;
            sum_d1_sq += d * d;
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float std_d1 = sqrtf(sum_d1_sq / 63.0f - mean_d1 * mean_d1);
        // second differences
        float sum_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = (float)xi[j+2] - 2.0f * (float)xi[j+1] + (float)xi[j];
            sum_abs_d2 += fabsf(d);
        }
        float mean_abs_d2 = sum_abs_d2 / 62.0f;
        // autocorrelation lag 1
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d1 = (float)xi[j] - mean;
            float d2 = (float)xi[j+1] - mean;
            num += d1 * d2;
            den += d1 * d1;
        }
        float ac1 = (den > 1e-8f) ? num / den : 0.0f;

        // feature vector
        feat[0] = (mean - f_mean[0]) / f_std[0];
        feat[1] = (std - f_mean[1]) / f_std[1];
        feat[2] = (maxv - f_mean[2]) / f_std[2];
        feat[3] = (minv - f_mean[3]) / f_std[3];
        feat[4] = ((maxv - minv) - f_mean[4]) / f_std[4];
        feat[5] = ((sum_abs_d1 / 63.0f) - f_mean[5]) / f_std[5];
        feat[6] = (std_d1 - f_mean[6]) / f_std[6];
        feat[7] = (max_abs_d1 - f_mean[7]) / f_std[7];
        feat[8] = (mean_abs_d2 - f_mean[8]) / f_std[8];
        feat[9] = (ac1 - f_mean[9]) / f_std[9];

        // hidden layer
        for (int u = 0; u < H; u++) {
            float val = b1[u];
            for (int j = 0; j < F; j++) val += feat[j] * W1[(long)j * H + u];
            hidden[u] = val > 0.0f ? val : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float val = b2[c];
            for (int u = 0; u < H; u++) val += hidden[u] * W2[(long)u * C + c];
            logits[c] = val;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```