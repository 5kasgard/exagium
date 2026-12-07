```hypothesis
Family: label-emb (linear model with a separate 256-bin embedding vector per feature, including ordinals).
Why: The adult data quantile-bins 6 ordinal features to 255 values. label-linear forces a linear effect per ordinal feature; label-emb learns an unconstrained vector per bin, capturing non-monotonic relationships. Inference cost is identical to label-linear (one 256-entry lookup per feature, same number of adds). The model has only 14×256×2 = 7168 weights, trained with Adam+L2.
Failure: If dev accuracy ≤ 0.8524 (label-linear), the extra capacity overfits or ordinal effects are truly linear.
```

```python
"""label-emb: Linear model with per-feature 256-bin embeddings for all features (ordinal and categorical).
Train: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x54424C31, d, H=0, C; float32 T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Embeddings: (d, 256, C)
    emb = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)

    # Precompute feature offsets for flat indexing
    offsets = np.arange(d) * 256

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]
            # Flat indices into emb_flat (d*256, C)
            flat_idx = xb + offsets          # (batch, d)
            # Gather embeddings: (batch, d, C)
            gathered = emb[flat_idx // 256, flat_idx % 256]  # equivalent to emb_flat[flat_idx]
            # Sum over features
            logits = gathered.sum(axis=1) + bias             # (batch, C)
            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)                    # (batch, C)

            # Gradient for bias
            grad_bias = grad_logits.sum(axis=0) + L2 * bias
            # Gradient for embeddings (scatter-add per feature)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                idx_j = flat_idx[:, j]       # (batch,)
                np.add.at(grad_emb[j], idx_j, grad_logits)
            grad_emb += L2 * emb

            # Adam update
            t += 1
            # Embeddings
            m_emb = 0.9 * m_emb + 0.1 * grad_emb
            v_emb = 0.999 * v_emb + 0.001 * grad_emb * grad_emb
            m_hat = m_emb / (1 - 0.9 ** t)
            v_hat = v_emb / (1 - 0.999 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Bias
            m_bias = 0.9 * m_bias + 0.1 * grad_bias
            v_bias = 0.999 * v_bias + 0.001 * grad_bias * grad_bias
            m_hat_b = m_bias / (1 - 0.9 ** t)
            v_hat_b = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_hat_b / (np.sqrt(v_hat_b) + 1e-8)

    # Write weights.bin (same layout as label-linear with H=0)
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```