```hypothesis
We propose "label-fm", a factorization machine with per-feature-value embeddings. The Adult dataset has strong categorical interactions (e.g., education × occupation) that a linear model cannot capture. FMs model pairwise interactions via low-rank embeddings, offering higher accuracy than label-linear with modest parameter count. If dev accuracy does not exceed label-linear (0.8524), it suggests interactions are not decisive or the embedding dimension is insufficient.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the d bytes as a categorical variable (256 values).
Learns: bias, linear weights [d,256], embeddings [d,256,K].
Output: binary weights.bin with magic 0x464D4C31, d, K, C=2, then float32 arrays.
Tunes embedding dimension K on the last 20% of train.in (file order)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FULL = 20
K_CHOICES = [4, 8, 16, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, K, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    n, d = X.shape
    # Initialize parameters
    bias = np.float32(0.0)
    lin = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d, 256, K)) * math.sqrt(6.0 / (256 + K))).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]
            # Forward
            logits = np.full(b, bias, dtype=np.float32)
            sum_emb = np.zeros((b, K), dtype=np.float32)
            sum_emb_sq = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                logits += lin[j, vals]
                e = emb[j, vals]                 # (b, K)
                sum_emb += e
                sum_emb_sq += e * e
            logits += 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            # Loss gradient
            p = sigmoid(logits)
            grad_logits = (p - yb).astype(np.float32)  # (b,)
            # Gradients
            dbias = grad_logits.mean()
            dlin = np.zeros_like(lin)
            demb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(dlin[j], vals, grad_logits)
                dlin[j] /= b
                # embedding gradient
                e = emb[j, vals]                 # (b, K)
                # dFM/de = grad_logits[:,None] * (sum_emb - e)
                g = grad_logits[:, None] * (sum_emb - e)
                np.add.at(demb[j], vals, g)
                demb[j] /= b
            # L2 regularization
            dlin += l2 * lin
            demb += l2 * emb
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * dbias
            v_bias = 0.999 * v_bias + 0.001 * dbias * dbias
            bias -= lr * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * dlin
            v_lin = 0.999 * v_lin + 0.001 * dlin * dlin
            lin -= lr * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # embeddings
            m_emb = 0.9 * m_emb + 0.1 * demb
            v_emb = 0.999 * v_emb + 0.001 * demb * demb
            emb -= lr * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)
    return bias, lin, emb

def evaluate(X, y, bias, lin, emb):
    n, d = X.shape
    K = emb.shape[2]
    logits = np.full(n, bias, dtype=np.float32)
    sum_emb = np.zeros((n, K), dtype=np.float32)
    sum_emb_sq = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        logits += lin[j, vals]
        e = emb[j, vals]
        sum_emb += e
        sum_emb_sq += e * e
    logits += 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_K, best_acc = None, -1.0
    for K in K_CHOICES:
        bias, lin, emb = train_fm(X_train, y_train, K, EPOCHS_TUNE, rng)
        acc = evaluate(X_val, y_val, bias, lin, emb)
        if acc > best_acc:
            best_acc, best_K = acc, K
    # Retrain on full data
    rng = np.random.default_rng(SEED)
    bias, lin, emb = train_fm(X, y, best_K, EPOCHS_FULL, rng)
    # Write weights
    # Format: magic, d, K, C, bias, lin[d*256], emb[d*256*K] (all float32 little-endian)
    out = struct.pack("<4i", 0x464D4C31, d, best_K, C)
    out += struct.pack("<f", bias)
    out += lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: one byte class index (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(wb + 16);
    float bias = *p++;                     // bias
    float *lin = p; p += (size_t)d * 256;  // linear weights [d][256]
    float *emb = p;                        // embeddings [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[64], sum_emb_sq[64];     // K <= 64 (our max is 32)
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias;
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += lin[(size_t)j * 256 + v];
            const float *e = emb + ((size_t)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = e[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```