```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: Adult income classification benefits from feature interactions (e.g., education × occupation, marital-status × relationship). A factorization machine captures all pairwise interactions via low-rank embeddings (dimension K), adding only O(d*256*K) parameters over linear. With K=8–16 it should beat label-linear (0.8524) while keeping inference fast (O(d*K) per item). 
Failure signal: If dev accuracy ≤ 0.8524 or instructions/item exceed label-linear by >2×, the interaction gain doesn't justify the cost.
```
```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: each of the 14 input bytes (0..255) gets a linear weight and a K-dim embedding.
Logit = bias + sum_j w[j, x_j] + 0.5*(||sum_j e[j, x_j]||^2 - sum_j ||e[j, x_j]||^2).
Hyperparameter K chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format: magic 0x464D3130, int32 d, K, C; float32 w[d*256], e[d*256*K], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 16, 32]  # factor dimensions to try on tuning split
MAGIC = 0x464D3130  # "FM10"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, K, epochs, rng):
    """X: (n, d) uint8, y: (n,) int64 (0/1). Returns (w, e, bias)."""
    n, d = X.shape
    w = np.zeros((d, 256), np.float32)
    e = np.zeros((d, 256, K), np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_e, v_e = np.zeros_like(e), np.zeros_like(e)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = len(yy)
            # forward
            linear = bias + np.sum(w[np.arange(d), xi.T], axis=0)  # (B,)
            sum_e = np.zeros((B, K), np.float32)
            sum_e_sq_per = np.zeros((B, K), np.float32)
            for j in range(d):
                ej = e[j, xi[:, j]]          # (B, K)
                sum_e += ej
                sum_e_sq_per += ej * ej
            interaction = 0.5 * np.sum(sum_e * sum_e - sum_e_sq_per, axis=1)
            logit = linear + interaction
            p = 1.0 / (1.0 + np.exp(-logit))
            # gradients
            dlogit = (p - yy) / B            # (B,)
            # linear weights
            for j in range(d):
                np.add.at(w, (j, xi[:, j]), dlogit)
            # embeddings
            for j in range(d):
                ej = e[j, xi[:, j]]          # (B, K)
                # grad = dlogit[:, None] * (sum_e - ej)
                grad = dlogit[:, None] * (sum_e - ej)
                np.add.at(e, (j, xi[:, j]), grad)
            # bias
            bias += np.sum(dlogit)
            # L2 regularization gradients
            w += L2 * w
            e += L2 * e
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w
            m_w = beta1 * m_w + (1 - beta1) * w
            v_w = beta2 * v_w + (1 - beta2) * (w * w)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            # e
            m_e = beta1 * m_e + (1 - beta1) * e
            v_e = beta2 * v_e + (1 - beta2) * (e * e)
            m_e_hat = m_e / (1 - beta1 ** t)
            v_e_hat = v_e / (1 - beta2 ** t)
            e -= LR * m_e_hat / (np.sqrt(v_e_hat) + eps)
            # bias
            m_b = beta1 * m_b + (1 - beta1) * bias
            v_b = beta2 * v_b + (1 - beta2) * (bias * bias)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)
    return w, e, bias


def evaluate(X, y, w, e, bias):
    n, d = X.shape
    K = e.shape[2]
    linear = bias + np.sum(w[np.arange(d), X.T], axis=0)
    sum_e = np.zeros((n, K), np.float32)
    sum_e_sq_per = np.zeros((n, K), np.float32)
    for j in range(d):
        ej = e[j, X[:, j]]
        sum_e += ej
        sum_e_sq_per += ej * ej
    interaction = 0.5 * np.sum(sum_e * sum_e - sum_e_sq_per, axis=1)
    logit = linear + interaction
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    # determine epochs from SAMPLES
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    epochs_tune = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    best_K, best_acc = CANDIDATE_K[0], -1.0
    for K in CANDIDATE_K:
        rng = np.random.default_rng(SEED + K)
        w, e, bias = train_fm(X_tr, y_tr, K, epochs_tune, rng)
        acc = evaluate(X_val, y_val, w, e, bias)
        if acc > best_acc:
            best_acc, best_K = acc, K
    # retrain on full data with best_K
    rng = np.random.default_rng(SEED)
    w, e, bias = train_fm(X, y, best_K, epochs_full, rng)
    # save weights
    # layout: magic, d, K, C; w[d*256]; e[d*256*K]; bias
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14 for adult). Output: one byte class index (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, K, C; float32 w[d*256], e[d*256*K], bias. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)d * 256 * (1L + K) * 4 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *w = (const float *)(hd + 4);
    const float *e = w + (long)d * 256;
    const float bias = e[(long)d * 256 * K];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = (float *)malloc(sizeof(float) * K);
    float *sum_e_sq = (float *)malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = bias;
        for (int kk = 0; kk < K; kk++) { sum_e[kk] = 0.0f; sum_e_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear += w[(long)j * 256 + v];
            const float *ej = e + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = ej[kk];
                sum_e[kk] += val;
                sum_e_sq[kk] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) interaction += sum_e[kk] * sum_e[kk] - sum_e_sq[kk];
        interaction *= 0.5f;
        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_e); free(sum_e_sq);
    return 0;
}
```