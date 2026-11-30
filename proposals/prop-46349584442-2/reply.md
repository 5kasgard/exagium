```hypothesis
Family: label-fm (Factorization Machine for fixed-byte label tasks).
Why: Character prediction relies heavily on pairwise interactions between context positions (e.g., "th"→'e', "qu"→'i'). A factorization machine captures all 120 pairwise position interactions via low-rank embeddings (K=8) with only O(d*K) parameters, using the classic (sum v)^2 - sum v^2 trick. This adds just K=8 interaction features to the linear embeddings (D=16 per position), yielding a 264-d feature vector → 65 classes. It should beat label-linear (0.3375) by modeling 2-gram effects while staying far cheaper than label-gbdt (131K Ir/item).
Failure signal: Dev accuracy ≤ 0.34 or Ir/item > 50k (indicating poor capacity/cost tradeoff).
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position linear embeddings (D=16) + pairwise FM interactions (K=8).
Features: concat_j L_j[x_j] (16*D) + 0.5*((sum_j V_j[x_j])^2 - sum_j V_j[x_j]^2) (K).
Output: linear (264 -> 65). Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(50, ceil(300000/n)).
Weights: magic 0x464D3131, d, D, K, C; float32 L[d][256][D], V[d][256][K], W[(d*D+K)][C], b[C]."""
import json, math, struct, sys

import numpy as np

D, K = 16, 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 300000, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return dlogits for cross-entropy with integer labels y."""
    m = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(m), y] -= 1.0
    return (probs / m).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16

    rng = np.random.default_rng(SEED)
    # L: [d, 256, D], V: [d, 256, K]
    L = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    # W: [d*D + K, C], b: [C]
    W = (rng.normal(0, 0.01, (d * D + K, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [L, V, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]

            # Linear features: [m, d*D]
            lin_feat = np.empty((m, d * D), np.float32)
            for j in range(d):
                lin_feat[:, j * D:(j + 1) * D] = L[j, xb[:, j]]

            # Interaction features: [m, K]
            sum_V = np.zeros((m, K), np.float32)
            sum_V_sq = np.zeros((m, K), np.float32)
            for j in range(d):
                vj = V[j, xb[:, j]]          # [m, K]
                sum_V += vj
                sum_V_sq += vj * vj
            inter_feat = 0.5 * (sum_V * sum_V - sum_V_sq)

            feat = np.concatenate([lin_feat, inter_feat], axis=1)   # [m, d*D+K]
            logits = feat @ W + b                                     # [m, C]

            grad_logits = softmax_cross_entropy_grad(logits, yb)      # [m, C]

            # Gradients
            grad_W = feat.T @ grad_logits + L2 * W                    # [d*D+K, C]
            grad_b = grad_logits.sum(axis=0)                          # [C]
            grad_feat = grad_logits @ W.T                             # [m, d*D+K]

            grad_lin = grad_feat[:, :d * D]                           # [m, d*D]
            grad_inter = grad_feat[:, d * D:]                         # [m, K]

            # Backprop through interaction: d/dV_j = grad_inter * (sum_V - V_j)
            # sum_V - V_j = sum_{i!=j} V_i
            grad_V = np.zeros_like(V)                                 # [d, 256, K]
            for j in range(d):
                # (sum_V - vj) for each sample
                vj = V[j, xb[:, j]]                                   # [m, K]
                factor = grad_inter * (sum_V - vj)                    # [m, K]
                # Accumulate per (j, byte_value)
                for byte_val in range(256):
                    mask = (xb[:, j] == byte_val)
                    if mask.any():
                        grad_V[j, byte_val] = factor[mask].sum(axis=0)

            # Backprop through linear: grad_L[j, byte_val] = sum grad_lin[:, j*D:(j+1)*D] for that byte
            grad_L = np.zeros_like(L)
            for j in range(d):
                for byte_val in range(256):
                    mask = (xb[:, j] == byte_val)
                    if mask.any():
                        grad_L[j, byte_val] = grad_lin[mask, j * D:(j + 1) * D].sum(axis=0)

            grads = [grad_L, grad_V, grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, K, C; L, V, W, b (all float32 little-endian)
    magic = 0x464D3131  # 'FM11'
    header = struct.pack("<5i", magic, d, D, K, C)
    out = header
    out += L.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: 1 byte class index (argmax, first max wins).
 * Weights format: int32 magic(0x464D3131), d, D, K, C; float32 L[d][256][D], V[d][256][K], W[(d*D+K)][C], b[C]. */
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
    if (nw < 20 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C = hd[4];
    if (d != 16 || D <= 0 || K <= 0 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    int feat_dim = d * D + K;
    long expected = 20L + 4L * ((long)d * 256 * D + (long)d * 256 * K + (long)feat_dim * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *L = (const float *)(hd + 5);
    const float *V = L + (long)d * 256 * D;
    const float *W = V + (long)d * 256 * K;
    const float *b = W + (long)feat_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * feat_dim);
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V_sq = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear features: concat_j L[j][xi[j]]
        float *fp = feat;
        for (int j = 0; j < d; j++) {
            const float *src = L + ((long)j * 256 + xi[j]) * D;
            memcpy(fp, src, D * sizeof(float));
            fp += D;
        }

        // Interaction features: 0.5 * ((sum V)^2 - sum V^2)
        memset(sum_V, 0, K * sizeof(float));
        memset(sum_V_sq, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *vj = V + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = vj[kk];
                sum_V[kk] += v;
                sum_V_sq[kk] += v * v;
            }
        }
        for (int kk = 0; kk < K; kk++) {
            *fp++ = 0.5f * (sum_V[kk] * sum_V[kk] - sum_V_sq[kk]);
        }

        // Scores = feat @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < feat_dim; f++) {
            float fv = feat[f];
            if (fv != 0.0f) {
                const float *wcol = W + (long)f * C;
                for (int c = 0; c < C; c++) scores[c] += fv * wcol[c];
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feat); free(sum_V); free(sum_V_sq); free(scores);
    return 0;
}
```