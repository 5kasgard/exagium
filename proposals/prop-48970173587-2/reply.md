```hypothesis
Family: label-fm (factorization machine with per-class embeddings). 
Why: Adult has strong feature interactions (e.g., education×occupation); FM models all pairwise interactions via low-rank embeddings, adding only O(d·k) parameters per class. With k=4 it should exceed label-linear's 0.8524 accuracy while staying well below label-gbdt's 7570 Ir/item.
Failure: If dev accuracy ≤ 0.8524 or Ir/item > 2000, the approach does not improve on the linear baseline.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each byte value (0..255) as a learned linear weight + k-dim embedding per class.
Exports: magic 0x464D4C31, d, k, C; float32 bias[C], L[C][d][256], E[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    assert d == X.shape[1]

    rng = np.random.default_rng(SEED)
    # Parameters: bias[C], L[C][d][256], E[C][d][256][K]
    bias = np.zeros(C, np.float32)
    L = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    E = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    params = [bias, L, E]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            logits = bias[None, :] + 0.0  # (1, C) -> will broadcast to (B, C)
            sum_f = np.zeros((B, C, K), np.float32)
            sum_sq_f = np.zeros((B, C, K), np.float32)

            for j in range(d):
                v = xb[:, j]                     # (B,)
                # linear part: L[c, j, v] -> (C, B) -> (B, C)
                logits += L[:, j, v].T
                # embedding part: E[c, j, v, :] -> (C, B, K) -> (B, C, K)
                e = E[:, j, v, :].transpose(1, 0, 2)
                sum_f += e
                sum_sq_f += e * e

            interaction = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=2)  # (B, C)
            logits += interaction

            # Softmax cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B  # (B, C)

            # Backward
            grad_bias = np.sum(grad_logits, axis=0)  # (C,)
            grad_L = np.zeros_like(L)
            grad_E = np.zeros_like(E)

            for j in range(d):
                v = xb[:, j]                     # (B,)
                # Linear gradients
                for c in range(C):
                    np.add.at(grad_L[c, j], v, grad_logits[:, c])

                # Embedding gradients
                # For each class c, latent f: grad_e = grad_logits[:,c] * (sum_f[:,c,f] - e[:,c,f])
                # e shape (B, C, K), sum_f shape (B, C, K)
                grad_e = grad_logits[:, :, None] * (sum_f - E[:, j, v, :].transpose(1, 0, 2))  # (B, C, K)
                for c in range(C):
                    for f in range(K):
                        np.add.at(grad_E[c, j, :, f], v, grad_e[:, c, f])

            # L2 regularization
            grad_bias += L2 * bias
            grad_L += L2 * L
            grad_E += L2 * E

            grads = [grad_bias, grad_L, grad_E]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights.bin
    # Layout: int32 magic, d, K, C; then float32 bias[C], L[C*d*256], E[C*d*256*K]
    magic = 0x464D4C31
    header = struct.pack("<4i", magic, d, K, C)
    blob = header
    blob += bias.astype("<f4").tobytes()
    blob += L.astype("<f4").tobytes()
    blob += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 bias[C], L[C][d][256], E[C][d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *L = bias + C;
    const float *E = L + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logits[256];  // C <= 256
        for (int c = 0; c < C; c++) logits[c] = bias[c];

        float sum_f[256][64];   // [C][K]
        float sum_sq_f[256][64];
        for (int c = 0; c < C; c++) for (int f = 0; f < K; f++) sum_f[c][f] = sum_sq_f[c][f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                logits[c] += L[(long)c * d * 256 + j * 256 + v];
                const float *e = E + ((long)c * d * 256 + j * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    sum_f[c][f] += val;
                    sum_sq_f[c][f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += 0.5f * (sum_f[c][f] * sum_f[c][f] - sum_sq_f[c][f]);
            logits[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```