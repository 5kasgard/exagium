```hypothesis
Family: label-stat-linear. Computes 9 statistical features per 64-byte window (mean, std, max absolute deviation, autocorrelation at lags 1 and 2, zero‑crossing rate, first/second difference energies) and fits a logistic regression. These features directly target the three anomaly types: level shift → mean change; spike → max deviation and difference energies; frequency change → autocorrelations and zero‑crossings. The model is tiny (9×2 weights) and inference costs ~600 FLOPs/window. If dev accuracy does not beat label‑linear, handcrafted statistics are insufficient and learned temporal features are needed.
```

```python
"""label-stat-linear: statistical features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 100
MAGIC = 0x53544154  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.empty((n, 9), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        mean = xi.mean()
        centered = xi - mean
        var = (centered * centered).mean()
        std = math.sqrt(var) if var > 0 else 0.0
        f[i, 0] = mean
        f[i, 1] = std
        f[i, 2] = np.abs(centered).max()
        # autocorrelation lag 1
        if var > 0:
            ac1 = (centered[:-1] * centered[1:]).sum() / (63 * var)
            ac2 = (centered[:-2] * centered[2:]).sum() / (62 * var)
        else:
            ac1 = ac2 = 0.0
        f[i, 3] = ac1
        f[i, 4] = ac2
        # zero-crossing rate of centered
        signs = np.sign(centered)
        zc = ((signs[:-1] * signs[1:]) < 0).sum()
        f[i, 5] = zc / 63.0
        # first difference energy
        diff1 = xi[1:] - xi[:-1]
        f[i, 6] = (diff1 * diff1).sum()
        # second difference energy
        diff2 = xi[2:] - 2 * xi[1:-1] + xi[:-2]
        f[i, 7] = (diff2 * diff2).sum()
        # placeholder for future use (kept for alignment)
        f[i, 8] = 0.0
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = 9
    Z = compute_features(X)
    n = Z.shape[0]

    # fixed split: last 20% for validation (file order)
    val_start = int(n * 0.8)
    Z_tr, Z_val = Z[:val_start], Z[val_start:]
    y_tr, y_val = y[:val_start], y[val_start:]

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t = epoch * (len(y_tr) // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        val_logits = Z_val @ W + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [W.copy(), b.copy()]

    # retrain on all data with best hyperparameters (same epochs, but we just use the best params from validation)
    W, b = best_params
    # one more pass on full data to stabilize (optional)
    for epoch in range(5):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip([W, b], [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<3i", MAGIC, F, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-stat-linear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 9) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;

        // centered, variance, std, max_abs_dev
        float centered[64];
        float var = 0.0f, max_abs = 0.0f;
        for (int j = 0; j < 64; j++) {
            centered[j] = xf[j] - mean;
            float c = centered[j];
            var += c * c;
            if (fabsf(c) > max_abs) max_abs = fabsf(c);
        }
        var /= 64.0f;
        float std = var > 0.0f ? sqrtf(var) : 0.0f;

        // autocorr lag 1, 2
        float ac1 = 0.0f, ac2 = 0.0f;
        if (var > 0.0f) {
            for (int j = 0; j < 63; j++) ac1 += centered[j] * centered[j + 1];
            ac1 /= (63.0f * var);
            for (int j = 0; j < 62; j++) ac2 += centered[j] * centered[j + 2];
            ac2 /= (62.0f * var);
        }

        // zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float s1 = centered[j] >= 0 ? 1.0f : -1.0f;
            float s2 = centered[j + 1] >= 0 ? 1.0f : -1.0f;
            if (s1 * s2 < 0) zc++;
        }
        float zcr = zc / 63.0f;

        // first difference energy
        float diff1_energy = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j + 1] - xf[j];
            diff1_energy += d * d;
        }

        // second difference energy
        float diff2_energy = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = xf[j + 2] - 2.0f * xf[j + 1] + xf[j];
            diff2_energy += d * d;
        }

        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_abs;
        feat[3] = ac1;
        feat[4] = ac2;
        feat[5] = zcr;
        feat[6] = diff1_energy;
        feat[7] = diff2_energy;
        feat[8] = 0.0f;

        // linear scores
        float scores[2] = {b[0], b[1]};
        for (int f = 0; f < F; f++) {
            float w0 = W[f * 2 + 0];
            float w1 = W[f * 2 + 1];
            scores[0] += feat[f] * w0;
            scores[1] += feat[f] * w1;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```