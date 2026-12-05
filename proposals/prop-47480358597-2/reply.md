```hypothesis
Family: label-fm (Factorization Machine). 
Why: The Adult dataset has strong pairwise interactions (e.g., education×occupation, marital-status×sex) that linear models miss. A factorization machine captures all pairwise interactions via low-rank embeddings (k=8), adding only ~32k parameters per class. It should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at far lower inference cost (no hidden layer, just 14×k×C mult-adds). 
Failure: If dev accuracy ≤ 0.853 or inference cost > label-linear, the factorization adds complexity without benefit.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each (feature, value) pair with a k-dim embedding and a linear weight.
Captures all pairwise interactions via dot products of summed embeddings.
Tunes k on last 20% of train.in, then retrains on all data.
Weights format: magic 0x464D3130, d, k, C; float32 bias[C], linear[C][d][256], emb[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 30
TUNE_EPOCHS = 5
K_CHOICES = [4, 8, 16]
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(C, d, k, rng):
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    emb = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
    return bias, linear, emb


def predict_scores(X, bias, linear, emb):
    """X: (N, d) uint8. Returns scores (N, C)."""
    N, d = X.shape
    C = bias.shape[0]
    k = emb.shape[3]
    scores = np.zeros((N, C), np.float32)
    for c in range(C):
        lin = bias[c] + np.sum(linear[c, np.arange(d), X.T], axis=0)  # (N,)
        sum_emb = np.zeros((N, k), np.float32)
        sum_sq_emb = np.zeros((N, k), np.float32)
        for j in range(d):
            e = emb[c, j, X[:, j], :]
            sum_emb += e
            sum_sq_emb += e * e
        inter = 0.5 * (np.sum(sum_emb * sum_emb, axis=1) - np.sum(sum_sq_emb, axis=1))
        scores[:, c] = lin + inter
    return scores


def accuracy(X, y, bias, linear, emb):
    scores = predict_scores(X, bias, linear, emb)
    preds = np.argmax(scores, axis=1)
    return np.mean(preds == y)


def train_epochs(X, y, bias, linear, emb, epochs, rng):
    n, d = X.shape
    C, _, _, k = emb.shape
    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(yb)
            # Forward
            scores = np.zeros((B, C), np.float32)
            emb_sum = np.zeros((C, B, k), np.float32)
            emb_sq_sum = np.zeros((C, B, k), np.float32)
            lin_part = np.zeros((C, B), np.float32)
            for c in range(C):
                lin = bias[c] + np.sum(linear[c, np.arange(d), Xb.T], axis=0)
                lin_part[c] = lin
                se = np.zeros((B, k), np.float32)
                sse = np.zeros((B, k), np.float32)
                for j in range(d):
                    e = emb[c, j, Xb[:, j], :]
                    se += e
                    sse += e * e
                emb_sum[c] = se
                emb_sq_sum[c] = sse
                inter = 0.5 * (np.sum(se * se, axis=1) - np.sum(sse, axis=1))
                scores[:, c] = lin + inter
            # Softmax + loss
            max_sc = np.max(scores, axis=1, keepdims=True)
            exp_sc = np.exp(scores - max_sc)
            probs = exp_sc / np.sum(exp_sc, axis=1, keepdims=True)
            # Backward
            dscores = probs
            dscores[np.arange(B), yb] -= 1
            dscores /= B
            # Gradients
            g_bias = np.zeros(C, np.float32)
            g_lin = np.zeros((C, d, 256), np.float32)
            g_emb = np.zeros((C, d, 256, k), np.float32)
            for c in range(C):
                dc = dscores[:, c]
                g_bias[c] = np.sum(dc)
                for j in range(d):
                    vals = Xb[:, j]
                    g_lin[c, j] += np.bincount(vals, weights=dc, minlength=256)
                    V = emb[c, j, vals, :]
                    grad_V = dc[:, np.newaxis] * (emb_sum[c] - V)
                    unique_vals, inv = np.unique(vals, return_inverse=True)
                    for iu, val in enumerate(unique_vals):
                        mask = (inv == iu)
                        g_emb[c, j, val] += np.sum(grad_V[mask], axis=0)
                g_lin[c] += L2 * linear[c]
                g_emb[c] += L2 * emb[c]
            # Adam update
            t += 1
            lr_t = LR * math.sqrt(1 - BETA2 ** t) / (1 - BETA1 ** t)
            m_bias = BETA1 * m_bias + (1 - BETA1) * g_bias
            v_bias = BETA2 * v_bias + (1 - BETA2) * g_bias * g_bias
            bias -= lr_t * m_bias / (np.sqrt(v_bias) + EPS)
            m_lin = BETA1 * m_lin + (1 - BETA1) * g_lin
            v_lin = BETA2 * v_lin + (1 - BETA2) * g_lin * g_lin
            linear -= lr_t * m_lin / (np.sqrt(v_lin) + EPS)
            m_emb = BETA1 * m_emb + (1 - BETA1) * g_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * g_emb * g_emb
            emb -= lr_t * m_emb / (np.sqrt(v_emb) + EPS)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Split for tuning: last 20%
    split = int(0.8 * n)
    train_X, train_y = X[:split], y[:split]
    tune_X, tune_y = X[split:], y[split:]

    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        bias, linear, emb = init_params(C, d, k, rng)
        train_epochs(train_X, train_y, bias, linear, emb, TUNE_EPOCHS, rng)
        acc = accuracy(tune_X, tune_y, bias, linear, emb)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, linear, emb = init_params(C, d, best_k, rng)
    train_epochs(X, y, bias, linear, emb, final_epochs, rng)

    # Write weights
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, best_k, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index (argmax).
 * Weights format: magic 0x464D3130, int32 d, k, C; float32 bias[C], linear[C][d][256], emb[C][d][256][k]. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 16 || d < 1 || d > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[256];  // max C=256
    float sum_emb[16], sum_sq_emb[16];  // max k=16

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            float sc = bias[c];
            // linear part
            for (int j = 0; j < d; j++) {
                sc += linear[((long)c * d + j) * 256 + xi[j]];
            }
            // embedding part
            for (int kk = 0; kk < k; kk++) {
                sum_emb[kk] = 0.0f;
                sum_sq_emb[kk] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                const float *e = &emb[(((long)c * d + j) * 256 + xi[j]) * k];
                for (int kk = 0; kk < k; kk++) {
                    float v = e[kk];
                    sum_emb[kk] += v;
                    sum_sq_emb[kk] += v * v;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < k; kk++) inter += sum_emb[kk] * sum_emb[kk] - sum_sq_emb[kk];
            sc += 0.5f