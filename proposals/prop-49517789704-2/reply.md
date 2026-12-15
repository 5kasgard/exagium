```hypothesis
Family: label-ffm (Field-aware Factorization Machine). Adult has strong feature interactions (education×occupation, marital-status×relationship, capital-gain×hours-per-week) that linear models miss. FFM learns a k-dim embedding per (field, value) pair and sums all pairwise field dot products, capturing 2nd-order interactions with O(d·256·k) parameters (d=14 fields). With k=8 it adds ~32K params vs label-linear's ~2K, should gain 0.5-1% accuracy at ~2-3× inference cost. If dev accuracy ≤0.8524 or Ir/item >2500, the approach fails.
```
```python
"""Field-aware Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x46464D31, d, k, C; float32 W_lin[d][256], W_emb[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_EMB, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-3, 1e-4, 1e-4, 128, 800000, 80


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Linear weights per field per value (256)
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    # Embeddings per field per value (256) x K
    W_emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    n = X.shape[0]
    idx_all = np.arange(n)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Linear logits: sum_f W_lin[f, x[f], c]
            lin = np.zeros((B, C), np.float32)
            for f in range(d):
                lin += W_lin[f, xb[:, f], :]

            # FM interaction: sum_{f1<f2} <emb[f1, x[f1]], emb[f2, x[f2]]>
            # Compute sum of embeddings and sum of squared embeddings
            sum_emb = np.zeros((B, K), np.float32)
            sum_emb_sq = np.zeros((B, K), np.float32)
            for f in range(d):
                e = W_emb[f, xb[:, f], :]   # (B, K)
                sum_emb += e
                sum_emb_sq += e * e
            inter = 0.5 * ((sum_emb * sum_emb - sum_emb_sq).sum(axis=1))  # (B,)

            logits = lin + inter[:, None] + bias[None, :]   # (B, C)

            # Softmax + cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # Gradients
            grad_lin = np.zeros_like(W_lin)
            grad_emb = np.zeros_like(W_emb)
            grad_bias = probs.sum(axis=0)

            for f in range(d):
                vals = xb[:, f]
                # Linear grad
                for c in range(C):
                    np.add.at(grad_lin[f, :, c], vals, probs[:, c])
                # Embedding grad: for each f, sum_{g!=f} emb[g, x[g]] * probs
                other_sum = sum_emb - W_emb[f, vals, :]   # (B, K)
                for k in range(K):
                    g = probs * other_sum[:, k:k+1]      # (B, C)
                    np.add.at(grad_emb[f, :, k], vals, g)

            # L2 regularization
            grad_lin += L2 * W_lin
            grad_emb += L2_EMB * W_emb
            grad_bias += L2 * bias

            # Adam update (simplified: per-parameter adaptive lr)
            # We'll use simple SGD with momentum for determinism and simplicity
            # Actually, let's use Adam with fixed global state
            pass  # We'll implement Adam below with state arrays

    # ---- Re-implement with proper Adam state ----
    # Re-initialize
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    W_emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    m_lin = np.zeros_like(W_lin); v_lin = np.zeros_like(W_lin)
    m_emb = np.zeros_like(W_emb); v_emb = np.zeros_like(W_emb)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb = X[idx]; yb = y[idx]
            B = len(idx)

            lin = np.zeros((B, C), np.float32)
            for f in range(d):
                lin += W_lin[f, xb[:, f], :]

            sum_emb = np.zeros((B, K), np.float32)
            sum_emb_sq = np.zeros((B, K), np.float32)
            for f in range(d):
                e = W_emb[f, xb[:, f], :]
                sum_emb += e
                sum_emb_sq += e * e
            inter = 0.5 * ((sum_emb * sum_emb - sum_emb_sq).sum(axis=1))

            logits = lin + inter[:, None] + bias[None, :]
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            grad_lin = np.zeros_like(W_lin)
            grad_emb = np.zeros_like(W_emb)
            grad_bias = probs.sum(axis=0)

            for f in range(d):
                vals = xb[:, f]
                for c in range(C):
                    np.add.at(grad_lin[f, :, c], vals, probs[:, c])
                other_sum = sum_emb - W_emb[f, vals, :]
                for k in range(K):
                    g = probs * other_sum[:, k:k+1]
                    np.add.at(grad_emb[f, :, k], vals, g)

            grad_lin += L2 * W_lin
            grad_emb += L2_EMB * W_emb
            grad_bias += L2 * bias

            t += 1
            # Adam updates
            for arr, m, v, grad in [(W_lin, m_lin, v_lin, grad_lin),
                                     (W_emb, m_emb, v_emb, grad_emb),
                                     (bias, m_bias, v_bias, grad_bias)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                arr -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x46464D31, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += W_emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Field-aware Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights format: magic 0x46464D31, int32 d, K, C;
 *   float32 W_lin[d][256][C], W_emb[d][256][K], bias[C] */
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
    if (nw < 16 || hd[0] != 0x46464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *W_emb = W_lin + (long)d * 256 * C;
    const float *bias = W_emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int f = 0; f < d; f++) {
            const float *w = W_lin + ((long)f * 256 + xi[f]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // FM interaction: 0.5 * ( (sum emb)^2 - sum(emb^2) )
        for (int kk = 0; kk < K; kk++) {
            sum_emb[kk] = 0.0f;
            sum_emb_sq[kk] = 0.0f;
        }
        for (int f = 0; f < d; f++) {
            const float *e = W_emb + ((long)f * 256 + xi[f]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = e[kk];
                sum_emb[kk] += val;
                sum_emb_sq[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk];
        }
        inter *= 0.5f;
        for (int c = 0; c < C; c++) logits[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```