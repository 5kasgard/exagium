```hypothesis
Factorization Machine (label-fm) with latent dimension k chosen on tuning split (k=2,4,8,16). Captures all pairwise feature interactions via low-rank embeddings, which the linear model misses. Adult has known strong interactions (education×occupation, marital-status×relationship). Inference: 14 features × k ops, ~2× linear cost. Expect dev accuracy ≥0.860 (beats label-linear 0.8524) at ≤1500 Ir/item. Fails if accuracy ≤0.853 or Ir/item >2000.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Encodes each of the 14 input bytes as a categorical feature with 256 values.
Learns per-value linear weight and k-dim embedding. Binary cross-entropy + Adam.
Exports: int32 magic 0x464D0001, d, k, C; float32 w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
K_CANDIDATES = [2, 4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def fm_forward(X, w, V, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # Linear term
    lin = np.zeros(n, np.float32)
    for j in range(d):
        lin += w[j, X[:, j]]
    # Interaction term: 0.5 * sum_l ( (sum_j V[j, x_j, l])^2 - sum_j V[j, x_j, l]^2 )
    inter = np.zeros(n, np.float32)
    for l in range(k):
        sum_v = np.zeros(n, np.float32)
        sum_v2 = np.zeros(n, np.float32)
        for j in range(d):
            v = V[j, X[:, j], l]
            sum_v += v
            sum_v2 += v * v
        inter += sum_v * sum_v - sum_v2
    inter *= 0.5
    return lin + inter


def train_fm(X, y, k, rng, n_epochs):
    n, d = X.shape
    # Init
    w = np.zeros((d, 256), np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yi = X[idx], y[idx]
            bsz = len(yi)
            # Forward
            lin = np.zeros(bsz, np.float32)
            sum_v = np.zeros((bsz, k), np.float32)
            sum_v2 = np.zeros((bsz, k), np.float32)
            for j in range(d):
                xj = xi[:, j]
                lin += w[j, xj]
                sum_v += V[j, xj, :]
                sum_v2 += V[j, xj, :] ** 2
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits = lin + inter
            # Gradients (binary cross-entropy)
            p = sigmoid(logits)
            grad_logit = (p - yi).astype(np.float32)  # dL/dlogit
            # Linear grads
            gw = np.zeros_like(w)
            for j in range(d):
                xj = xi[:, j]
                for val in range(256):
                    mask = (xj == val)
                    if np.any(mask):
                        gw[j, val] = np.mean(grad_logit[mask]) + L2 * w[j, val]
            # Embedding grads
            gV = np.zeros_like(V)
            for l in range(k):
                sv = sum_v[:, l]
                sv2 = sum_v2[:, l]
                for j in range(d):
                    xj = xi[:, j]
                    vjl = V[j, xj, l]
                    # dinter/dv_jl = v_jl * (sv - v_jl)
                    # Actually: inter = 0.5 * sum_m (sv_m^2 - sv2_m)
                    # dinter/dv_jl = 0.5 * (2*sv_l * 1 - 2*v_jl) = sv_l - v_jl
                    # So dL/dv_jl = grad_logit * (sv_l - v_jl)
                    for val in range(256):
                        mask = (xj == val)
                        if np.any(mask):
                            v = V[j, val, l]
                            gV[j, val, l] = np.mean(grad_logit[mask] * (sv[mask] - v)) + L2 * v
            # Adam update
            t += 1
            for arr, m, v, g in [(w, mw, vw, gw), (V, mV, vV, gV)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                arr -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return w, V


def eval_fm(X, y, w, V, k):
    logits = fm_forward(X, w, V, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    n = X_all.shape[0]
    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, X_tune = X_all[:split], X_all[split:]
    y_tr, y_tune = y_all[:split], y_all[split:]

    best_k, best_acc = K_CANDIDATES[0], -1.0
    for k in K_CANDIDATES:
        w, V = train_fm(X_tr, y_tr, k, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr))))
        acc = eval_fm(X_tune, y_tune, w, V, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data
    w, V = train_fm(X_all, y_all, best_k, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # Export weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D0001, d, best_k, C)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output: 1 byte class (0/1).
 * Weights format: int32 magic(0x464D0001), d, k, C; float32 w[d][256], V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256L * (1L + k);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d); return 3; }

        float lin = 0.0f;
        float sum_v[16] = {0};
        float sum_v2[16] = {0};

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += w[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * k;
            for (int l = 0; l < k; l++) {
                float val = Vj[l];
                sum_v[l] += val;
                sum_v2[l] += val * val;
            }
        }
        float inter = 0.0f;
        for (int l = 0; l < k; l++) inter += sum_v[l] * sum_v[l] - sum_v2[l];
        inter *= 0.5f;
        float logit = lin + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```