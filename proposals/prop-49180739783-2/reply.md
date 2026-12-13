```hypothesis
Factorization Machine (FM) with shared embeddings for all 14 features (treated as categorical with 256 values each). FM adds pairwise interactions via low-rank dot products, which capture feature crosses that linear models miss, while keeping inference O(d·D) with D=8. On Adult, feature interactions (e.g., education×occupation) are known to boost accuracy. If dev accuracy ≤ label-linear (0.8524) or Ir/item exceeds 1000, the model does not justify its complexity.
```
```python
import json, math, struct, sys

import numpy as np

# hyper-parameter grid searched on the tuning split (last 20% of train.in)
GRID = [
    {"D": 4, "LR": 0.02, "L2": 1e-4, "EPOCHS": 60},
    {"D": 8, "LR": 0.01, "L2": 1e-4, "EPOCHS": 50},
    {"D": 16, "LR": 0.005, "L2": 1e-4, "EPOCHS": 40},
]
SEED, BATCH = 1, 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, d, D, lr, l2, epochs, rng):
    n = X.shape[0]
    # parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), np.float32)
    v = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)
            sum_v = np.sum(v[np.arange(d), xb.T], axis=0)          # (B, D)
            sum_v_sq = np.sum(v[np.arange(d), xb.T] ** 2, axis=0)  # (B, D)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            logit = linear + inter
            # gradient of binary cross-entropy
            p = 1.0 / (1.0 + np.exp(-logit))
            g = (p - yb).astype(np.float32)        # (B,)
            # gradients
            gw0 = g.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for j in range(d):
                cat = xb[:, j]
                np.add.at(gw[j], cat, g / BATCH)
                vj = v[j, cat]                     # (B, D)
                gvj = (g[:, None] * (sum_v - vj)) / BATCH
                np.add.at(gv[j], cat, gvj)
            # L2
            gw += l2 * w
            gv += l2 * v
            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= lr * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)
    return w0, w, v

def eval_fm(X, y, d, D, w0, w, v):
    linear = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    sum_v = np.sum(v[np.arange(d), X.T], axis=0)
    sum_v_sq = np.sum(v[np.arange(d), X.T] ** 2, axis=0)
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    logit = linear + inter
    pred = (logit > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    # split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_weights = -1, None, None
    for hp in GRID:
        rng_hp = np.random.default_rng(SEED + hash(str(hp)) % 2**32)
        w0, w, v = train_fm(X_tr, y_tr, d, **hp, rng=rng_hp)
        acc = eval_fm(X_va, y_va, d, hp["D"], w0, w, v)
        if acc > best_acc:
            best_acc, best_params, best_weights = acc, hp, (w0, w, v)
    # retrain on full data with best params
    rng_full = np.random.default_rng(SEED + 12345)
    w0, w, v = train_fm(X, y, d, **best_params, rng=rng_full)
    D = best_params["D"]
    # export: magic, d, D, C=2, w0, w[d*256], v[d*256*D] (all float32 little-endian)
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, D, 2)
    out += np.array(w0, dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C != 2 || d < 1 || D < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * D;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * D);
    float *sum_v_sq = malloc(sizeof(float) * D);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = w0;
        for (int j = 0; j < D; j++) { sum_v[j] = 0.0f; sum_v_sq[j] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int cat = xi[j];
            linear += w[(long)j * 256 + cat];
            const float *vj = v + ((long)j * 256 + cat) * D;
            for (int t = 0; t < D; t++) {
                float val = vj[t];
                sum_v[t] += val;
                sum_v_sq[t] += val * val;
            }
        }
        float inter = 0.0f;
        for (int t = 0; t < D; t++) inter += sum_v[t] * sum_v[t] - sum_v_sq[t];
        inter *= 0.5f;
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```