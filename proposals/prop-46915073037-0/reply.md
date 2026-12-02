```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which suits optdigits where pixel combinations (strokes) matter. With k=4 factors per class, the model has ~800k parameters and inference cost O(d*k*C) ≈ 2560 FLOPs/item, faster than label-mlp16. If dev accuracy does not exceed label-linear (0.9613) by ≥0.5%, the hypothesis fails.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes each byte as categorical (0..255).
Learns per-class bias, linear weights, and k-dim embeddings. Adam lr=3e-3, L2=1e-4, batch=64.
Tunes k on last 20% of train, then retrains on all.
Weights format: magic 0x464D4C31, d, C, k; float32 bias[C], linear[C][d][256], emb[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [2, 4, 8]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, C, d, k, rng, n_iter):
    # X: (n, d) uint8, y: (n,) int64
    n = X.shape[0]
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    emb = np.zeros((C, d, 256, k), np.float32)
    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for _ in range(n_iter):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # forward
            scores = bias[None, :]  # (bsz, C)
            for j in range(d):
                scores += linear[:, j, xb[:, j]].T  # (bsz, C)
            # interaction term
            for c in range(C):
                sum_v = np.zeros(k, np.float32)
                sum_v_sq = np.zeros(k, np.float32)
                for j in range(d):
                    v = emb[c, j, xb[:, j], :]  # (bsz, k)
                    sum_v += v.sum(0)
                    sum_v_sq += (v*v).sum(0)
                inter = 0.5 * np.sum(sum_v**2 - sum_v_sq)
                scores[:, c] += inter
            # softmax + grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # (bsz, C)
            # gradients
            g_bias = probs.sum(0)  # (C,)
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                for c in range(C):
                    g_lin[c, j, xb[:, j]] += probs[:, c][:, None]
            # embedding grads: for each sample, each class, each feature
            # We compute per-sample per-class interaction grad and accumulate
            for i in range(bsz):
                xi = xb[i]
                pi = probs[i]  # (C,)
                for c in range(C):
                    if pi[c] == 0: continue
                    sum_v = np.zeros(k, np.float32)
                    for j in range(d):
                        sum_v += emb[c, j, xi[j], :]
                    for j in range(d):
                        v = emb[c, j, xi[j], :]
                        g_emb[c, j, xi[j], :] += pi[c] * (sum_v - v)
            # L2 regularization
            g_bias += L2 * bias
            g_lin += L2 * linear
            g_emb += L2 * emb
            # Adam update
            t += 1
            for param, grad, m, v in [(bias, g_bias, m_bias, v_bias),
                                      (linear, g_lin, m_lin, v_lin),
                                      (emb, g_emb, m_emb, v_emb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return bias, linear, emb

def evaluate(X, y, C, d, k, bias, linear, emb):
    n = X.shape[0]
    scores = np.zeros((n, C), np.float32)
    scores += bias[None, :]
    for j in range(d):
        scores += linear[:, j, X[:, j]].T
    for c in range(C):
        sum_v = np.zeros((n, k), np.float32)
        sum_v_sq = np.zeros((n, k), np.float32)
        for j in range(d):
            v = emb[c, j, X[:, j], :]
            sum_v += v
            sum_v_sq += v*v
        inter = 0.5 * np.sum(sum_v**2 - sum_v_sq, axis=1)
        scores[:, c] += inter
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_va, y_va = X_all[split:], y_all[split:]
    rng = np.random.default_rng(SEED)
    n_iter = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    best_k, best_acc = 0, -1.0
    for k in K_CANDIDATES:
        bias, linear, emb = train_fm(X_tr, y_tr, C, d, k, rng, n_iter)
        acc = evaluate(X_va, y_va, C, d, k, bias, linear, emb)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # retrain on all data
    n_iter_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, linear, emb = train_fm(X_all, y_all, C, d, best_k, rng, n_iter_full)
    # write weights
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, C, best_k)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    size_t bias_sz = C;
    size_t lin_sz = (size_t)C * d * 256;
    size_t emb_sz = (size_t)C * d * 256 * k;
    size_t total_floats = bias_sz + lin_sz + emb_sz;
    if (nw != 16 + 4L * (long)total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + bias_sz;
    const float *emb = linear + lin_sz;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v = malloc(k * sizeof(float));
    float *sum_v_sq = malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        // linear term
        for (int j = 0; j < d; j++) {
            const float *lin_j = linear + ((size_t)j * 256 * C);
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) scores[c] += lin_j[v * C + c];
        }
        // interaction term per class
        for (int c = 0; c < C; c++) {
            memset(sum_v, 0, k * sizeof(float));
            memset(sum_v_sq, 0, k * sizeof(float));
            const float *emb_c = emb + ((size_t)c * d * 256 * k);
            for (int j = 0; j < d; j++) {
                const float *v = emb_c + ((size_t)j * 256 + xi[j]) * k;
                for (int f = 0; f < k; f++) {
                    float val = v[f];
                    sum_v[f] += val;
                    sum_v_sq[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < k; f++) inter += sum_v[f]*sum_v[f] - sum_v_sq[f];
            scores[c] += 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```