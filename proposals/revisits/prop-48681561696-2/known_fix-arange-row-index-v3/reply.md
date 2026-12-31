```hypothesis
Factorization Machine (degree 2) with small latent dimension (k=4) captures pairwise feature interactions
efficiently. On this tabular task with 14 binned features, FMs are known to work well and add only
~364 multiply-adds per item. If dev accuracy <= 0.8524 or latency >= label-mlp16, the model fails.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [2, 4, 8]
LR_CHOICES = [0.01, 0.03, 0.1]
EPOCHS_TUNE = 5
EPOCHS_FULL = 30
BATCH = 256
L2_W = 1e-4
L2_V = 1e-4
MOMENTUM = 0.9

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode(card, X):
    d = card["input"]["bytes"]
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            mu, sd = X[:, j].astype(np.float64).mean(), X[:, j].astype(np.float64).std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc

def train_fm(X, y, d, k, lr, epochs, rng):
    n = X.shape[0]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), np.float32)
    V = (rng.uniform(-0.01, 0.01, (d, 256, k)) * np.sqrt(6.0 / k)).astype(np.float32)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)
            inter = np.zeros(len(yb), np.float32)
            for j1 in range(d):
                v1 = V[j1, xb[:, j1]]  # (B, k)
                for j2 in range(j1+1, d):
                    v2 = V[j2, xb[:, j2]]
                    inter += np.sum(v1 * v2, axis=1)
            logit = linear + inter
            # sigmoid gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)  # (B,)
            # gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                gw[j, xb[:, j]] += grad
                v1 = V[j, xb[:, j]]  # (B, k)
                for j2 in range(j+1, d):
                    v2 = V[j2, xb[:, j2]]
                    gV[j, xb[:, j]] += np.outer(grad, v2).T  # (k, B) -> sum over B
                    gV[j2, xb[:, j2]] += np.outer(grad, v1).T
            gw /= BATCH; gV /= BATCH
            gw += L2_W * w; gV += L2_V * V
            # momentum update
            vw = MOMENTUM * vw + (1 - MOMENTUM) * gw
            vV = MOMENTUM * vV + (1 - MOMENTUM) * gV
            w -= lr * vw
            V -= lr * vV
            w0 -= lr * (MOMENTUM * 0 + (1 - MOMENTUM) * gw0)  # no momentum for scalar
    return w0, w, V

def eval_fm(X, y, w0, w, V, d, k):
    n = X.shape[0]
    linear = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    inter = np.zeros(n, np.float32)
    for j1 in range(d):
        v1 = V[j1, X[:, j1]]
        for j2 in range(j1+1, d):
            v2 = V[j2, X[:, j2]]
            inter += np.sum(v1 * v2, axis=1)
    logit = linear + inter
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]
    best_acc, best_k, best_lr = -1, 4, 0.03
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            w0, w, V = train_fm(X_tr, y_tr, d, k, lr, EPOCHS_TUNE, rng)
            acc = eval_fm(X_va, y_va, w0, w, V, d, k)
            if acc > best_acc:
                best_acc, best_k, best_lr = acc, k, lr
    # retrain on all data
    w0, w, V = train_fm(X, y, d, best_k, best_lr, EPOCHS_FULL, rng)
    # export
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 8) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * k * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = *p++;                     // 1
    const float *w = p; p += (long)d * 256;  // d x 256
    const float *V = p;                  // d x 256 x k
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        for (int j = 0; j < d; j++) score += w[j * 256 + xi[j]];
        for (int j1 = 0; j1 < d; j1++) {
            const float *v1 = V + ((long)j1 * 256 + xi[j1]) * k;
            for (int j2 = j1 + 1; j2 < d; j2++) {
                const float *v2 = V + ((long)j2 * 256 + xi[j2]) * k;
                for (int f = 0; f < k; f++) score += v1[f] * v2[f];
            }
        }
        unsigned char pred = score > 0.0f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```