```hypothesis
Family: label-fm (Factorization Machine for tabular byte features).
Why: Adult has strong pairwise interactions (education×occupation, marital×relationship) that linear models miss. A rank-k FM captures all pairwise interactions via latent vectors, adding only O(d*256*k) params and O(d*k) inference. With k=8 it should exceed label-linear (0.8524) near label-mlp16 (0.8591) at lower CPU cost than MLP/GBDT.
Failure signal: dev accuracy ≤ 0.853 or Ir/item ≥ 2000 (worse than label-linear on cost/accuracy).
```

```python
"""Factorization Machine for tabular byte features: linear + rank-k pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exported: int32 magic 0x464D3130, d, k, C; float32 W_lin[d][256][C], W_fm[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-4, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Build per-column one-hot / z-score encodings (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # FM: linear weights (d, 256, C) and factor weights (d, 256, K)
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    W_fm = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_lin = np.zeros_like(W_lin); v_lin = np.zeros_like(W_lin)
    m_fm = np.zeros_like(W_fm); v_fm = np.zeros_like(W_fm)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = xi.shape[0]

            # Gather embeddings
            lin_emb = np.stack([W_lin[j, xi[:, j]] for j in range(d)], axis=1)  # (B, d, C)
            fm_emb  = np.stack([W_fm [j, xi[:, j]] for j in range(d)], axis=1)  # (B, d, K)

            # Linear logits: sum_j lin_emb[b,j,:] + bias
            logits_lin = lin_emb.sum(axis=1) + bias  # (B, C)

            # FM logits: 0.5 * [ (sum_j v_j)^2 - sum_j v_j^2 ] per class? No, FM is class-independent factors.
            # Standard FM: single set of factors for all classes, output is scalar per example.
            # For multi-class: one factor matrix per class (k per class) or shared factors with class-specific output.
            # We'll use shared factors + class-specific linear (standard approach).
            # FM term: sum_{i<j} <v_i, v_j> = 0.5 * ( (sum v_i)^2 - sum v_i^2 )
            sum_v = fm_emb.sum(axis=1)                 # (B, K)
            sum_v2 = (fm_emb * fm_emb).sum(axis=1)     # (B, K)
            fm_term = 0.5 * ((sum_v * sum_v).sum(axis=1, keepdims=True) - sum_v2.sum(axis=1, keepdims=True))  # (B, 1)

            logits = logits_lin + fm_term              # (B, C)

            # Softmax + gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B  # (B, C)

            # Gradients
            # dL/dlogits = probs
            # Linear weights: for each j, scatter probs to W_lin[j, xi[:,j]]
            grad_lin = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(grad_lin[j], xi[:, j], probs)  # (256, C)
            grad_lin += L2 * W_lin

            # Bias
            grad_bias = probs.sum(axis=0) + L2 * bias

            # FM weights: dL/d(fm_term) = probs.sum(axis=1)  (B,)
            # fm_term = 0.5 * ( (sum v)^2 - sum v^2 )
            # d(fm_term)/d v_i = sum_v - v_i
            d_fm = probs.sum(axis=1)[:, None]  # (B, 1)
            sum_v_b = sum_v  # (B, K)
            grad_fm = np.zeros_like(W_fm)
            for j in range(d):
                v_ij = fm_emb[:, j, :]  # (B, K)
                g = d_fm * (sum_v_b - v_ij)  # (B, K)
                np.add.at(grad_fm[j], xi[:, j], g)
            grad_fm += L2_FM * W_fm

            # Adam updates
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [
                (W_lin, grad_lin, m_lin, v_lin),
                (W_fm,  grad_fm,  m_fm,  v_fm),
                (bias,  grad_bias, m_bias, v_bias)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += W_fm.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: magic 0x464D3130, d, K, C; float32 W_lin[d][256][C], W_fm[d][256][K], bias[C]. */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 16L
        + 4L * (long)d * 256 * C          // W_lin
        + 4L * (long)d * 256 * K          // W_fm
        + 4L * C;                         // bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *W_fm  = W_lin + (long)d * 256 * C;
    const float *bias  = W_fm  + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *sum_v  = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // FM part: 0.5 * ( (sum v)^2 - sum v^2 )
        for (int u = 0; u < K; u++) { sum_v[u] = 0.0f; sum_v2[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = W_fm + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float val = v[u];
                sum_v[u]  += val;
                sum_v2[u] += val * val;
            }
        }
        float fm_term = 0.0f;
        for (int u = 0; u < K; u++) {
            fm_term += sum_v[u] * sum_v[u] - sum_v2[u];
        }
        fm_term *= 0.5f;
        for (int c = 0; c < C; c++) logits[c] += fm_term;

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```