```hypothesis
Factorization Machine (FM) with per-value embeddings captures pairwise feature interactions that logistic regression misses. Adult's 14 columns (mix of binned ordinal and categorical) benefit from low-rank interactions; a factor dimension of 8 adds only ~32k parameters, keeping inference fast. If dev accuracy does not exceed label-linear's 0.8524 by ≥0.005 (i.e. <0.8574), the family fails.
```
```python
"""Factorization Machine family for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the d=14 fields as 256 categorical values (0-255). Learns:
  bias, linear weight per (field,value), factor vector per (field,value) of size k.
Trains with Adam on binary cross-entropy. Hyperparameters (k, lr, L2, epochs) chosen
on the last 20% tuning split, then retrained on all train data.
Weights format: magic 0x464D3100, int32 d,k,C; float32 bias, linear[d*256], factors[d*256*k]."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
L2_CHOICES = [1e-4, 1e-3]
SEED = 1
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, bias, linear, factors, d, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n = X.shape[0]
    logits = np.full(n, bias, dtype=np.float32)
    # linear part
    for j in range(d):
        logits += linear[j * 256 + X[:, j]]
    # interaction part
    for f in range(k):
        S = np.zeros(n, dtype=np.float32)
        S2 = np.zeros(n, dtype=np.float32)
        for j in range(d):
            vals = factors[(j * 256 + X[:, j]) * k + f]
            S += vals
            S2 += vals * vals
        logits += 0.5 * (S * S - S2)
    return logits

def fm_backward(X, y, logits, bias, linear, factors, d, k, l2):
    """Compute gradients for one minibatch. Returns (gb, gl, gf)."""
    n = X.shape[0]
    # gradient of loss w.r.t logits: sigmoid(logits) - y
    sig = 1.0 / (1.0 + np.exp(-logits))
    grad_logit = (sig - y).astype(np.float32)  # (n,)
    gb = grad_logit.mean()
    gl = np.zeros_like(linear)
    gf = np.zeros_like(factors)
    # linear gradients
    for j in range(d):
        idx = j * 256 + X[:, j]
        np.add.at(gl, idx, grad_logit)
    gl /= n
    gl += l2 * linear
    # factor gradients
    for f in range(k):
        S = np.zeros(n, dtype=np.float32)
        for j in range(d):
            idx = (j * 256 + X[:, j]) * k + f
            S += factors[idx]
        for j in range(d):
            idx = (j * 256 + X[:, j]) * k + f
            v = factors[idx]
            g = grad_logit * (S - v)
            np.add.at(gf, idx, g)
    gf /= n
    gf += l2 * factors
    return gb, gl, gf

def train_fm(X, y, d, k, lr, l2, epochs, batch, rng):
    n = X.shape[0]
    # initialize parameters
    bias = 0.0
    linear = np.zeros(d * 256, dtype=np.float32)
    factors = rng.uniform(-0.01, 0.01, size=(d * 256 * k,)).astype(np.float32)
    # Adam state
    mb, vb = 0.0, 0.0
    ml, vl = np.zeros_like(linear), np.zeros_like(linear)
    mf, vf = np.zeros_like(factors), np.zeros_like(factors)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            logits = fm_forward(xb, bias, linear, factors, d, k)
            gb, gl, gf = fm_backward(xb, yb, logits, bias, linear, factors, d, k, l2)
            t += 1
            # Adam updates
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            bias -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
            ml = 0.9 * ml + 0.1 * gl
            vl = 0.999 * vl + 0.001 * gl * gl
            linear -= lr * (ml / (1 - 0.9 ** t)) / (np.sqrt(vl / (1 - 0.999 ** t)) + 1e-8)
            mf = 0.9 * mf + 0.1 * gf
            vf = 0.999 * vf + 0.001 * gf * gf
            factors -= lr * (mf / (1 - 0.9 ** t)) / (np.sqrt(vf / (1 - 0.999 ** t)) + 1e-8)
    return bias, linear, factors

def evaluate(X, y, bias, linear, factors, d, k):
    logits = fm_forward(X, bias, linear, factors, d, k)
    pred = (logits >= 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = n - n // 5
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    best_cfg = None
    rng_base = np.random.default_rng(SEED)

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # deterministic seed per config
                seed = int(rng_base.integers(2**32))
                rng = np.random.default_rng(seed)
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
                bias, linear, factors = train_fm(X_train, y_train, d, k, lr, l2, epochs, BATCH, rng)
                acc = evaluate(X_tune, y_tune, bias, linear, factors, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (bias, linear, factors)
                    best_cfg = (k, lr, l2, epochs)

    # retrain on full data with best config
    k, lr, l2, epochs = best_cfg
    seed = int(rng_base.integers(2**32))
    rng = np.random.default_rng(seed)
    bias, linear, factors = train_fm(X, y, d, k, lr, l2, epochs, BATCH, rng)

    # write weights
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += factors.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per field). Output: one byte class index (0 or 1).
 * Weights format: magic 0x464D3100, int32 d,k,C; float32 bias, linear[d*256], factors[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d <= 0 || k < 0 || C != 2) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *factors = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float logit = bias;
        for (int j = 0; j < d; j++) {
            logit += linear[j * 256 + xi[j]];
        }
        for (int f = 0; f < k; f++) {
            float S = 0.0f, S2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = factors[((long)j * 256 + xi[j]) * k + f];
                S += v;
                S2 += v * v;
            }
            logit += 0.5f * (S * S - S2);
        }
        out_byte = (logit >= 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```