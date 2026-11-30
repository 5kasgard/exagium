```hypothesis
Family: label-emb (shared byte embedding + position-specific linear heads).
Why: The linear model uses 16 independent 256×65 lookup tables (266k params). A shared 256×E embedding (E=32) plus 16 position-specific E×65 heads cuts params to ~41k, forcing generalization across positions while retaining position sensitivity. This should improve accuracy over label-linear by reducing overfitting and lower CPU cost due to fewer multiply-adds per item.
Failure: If dev accuracy ≤ 0.3375 (label-linear), the factorization is too restrictive for this task.
```

```python
"""label-emb: shared byte embedding + position-specific linear heads.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x454D424C, int32 d,E,C; float32 emb[256*E], Wpos[d*E*C], bias[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split conceptually)
E = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient wrt logits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embedding: (256, E)
    emb = rng.normal(0, 1.0 / math.sqrt(E), size=(256, E)).astype(np.float32)
    # pos_weights: (d, E, C)
    Wpos = rng.uniform(-math.sqrt(6.0 / (E + C)), math.sqrt(6.0 / (E + C)), size=(d, E, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    params = [emb, Wpos, bias]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            logits = np.broadcast_to(bias, (bsz, C)).copy()  # (bsz, C)
            for j in range(d):
                emb_j = emb[xb[:, j]]            # (bsz, E)
                logits += emb_j @ Wpos[j]        # (bsz, C)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (bsz, C)

            # Gradients
            g_bias = g_logits.sum(axis=0).astype(np.float32)
            g_Wpos = np.zeros_like(Wpos)
            g_emb = np.zeros_like(emb)

            for j in range(d):
                emb_j = emb[xb[:, j]]            # (bsz, E)
                g_Wpos[j] = emb_j.T @ g_logits   # (E, C)
                g_emb_j = g_logits @ Wpos[j].T   # (bsz, E)
                # scatter-add into g_emb
                np.add.at(g_emb, xb[:, j], g_emb_j)

            # L2 regularization
            g_emb += L2 * emb
            g_Wpos += L2 * Wpos
            # bias not regularized

            grads = [g_emb, g_Wpos, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x454D424C  # "L B M E" little-endian
    header = struct.pack("<4i", magic, d, E, C)
    emb_bytes = emb.astype("<f4").tobytes()
    Wpos_bytes = Wpos.astype("<f4").tobytes()
    bias_bytes = bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + Wpos_bytes + bias_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights: magic 0x454D424C, int32 d,E,C; float32 emb[256*E], Wpos[d*E*C], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (256L * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *Wpos = emb + 256L * E;
    const float *bias = Wpos + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(logits, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            const float *emb_row = emb + (long)b * E;
            const float *W = Wpos + (long)j * E * C;
            for (int c = 0; c < C; c++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) {
                    sum += emb_row[e] * W[(long)e * C + c];
                }
                logits[c] += sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```