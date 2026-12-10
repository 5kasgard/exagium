```hypothesis
Family: label-gam (Generalized Additive Model with per-feature lookup tables).
Why: The adult dataset has 6 ordinal features that label-linear treats as linear (z-scored). A GAM learns a separate weight for each of the 256 quantile bins per feature, capturing non-linear effects without interactions. This adds only ~14k parameters (14 features × 256 bins × 2 classes) and keeps inference at ~14 adds per record. It should beat label-linear's 0.8524 accuracy while staying near its 719 Ir/item cost.
Failure signal: If dev accuracy ≤ 0.855, the extra capacity does not help and the model is not worth the added complexity.
```

```python
"""label-gam: Generalized Additive Model for tabular label tasks.
Each feature (0-255) gets a per-class weight vector; logits = sum_j W_j[x_j] + b.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x47414D31, d, H=0, C; float32 T[d][256][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x47414D31  # "GAM1"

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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Identity encoding: each feature value 0..255 gets its own weight (256 per feature)
    # Total encoded dimension = d * 256
    k = d * 256
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute one-hot indices: for each feature j, offset = j*256
    # Z is not materialized; we compute gradients by indexing into W.
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = len(yy)

            # Logits: for each class c, sum_j W[j*256 + xi_ij, c] + b[c]
            logits = np.zeros((B, C), np.float32)
            for c in range(C):
                logits[:, c] = b[c]
            for j in range(d):
                off = j * 256
                wj = W[off:off+256]          # (256, C)
                logits += wj[xi[:, j]]       # (B, C)

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # Gradients for W and b
            grad_W = np.zeros_like(W)
            grad_b = grad_logits.sum(axis=0)
            for j in range(d):
                off = j * 256
                # For each feature value v, accumulate grad_logits where xi[:,j]==v
                # Use np.add.at for unsorted segment sum
                np.add.at(grad_W[off:off+256], xi[:, j], grad_logits)

            # L2 regularization on W only
            grad_W += L2 * W

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: reshape W to (d, 256, C) as float32 little-endian
    T = W.reshape(d, 256, C).astype("<f4")
    b = b.astype("<f4")
    out = struct.pack("<4i", MAGIC, d, 0, C) + T.tobytes() + b.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gam inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index (argmax).
 * Weights format: int32 magic 0x47414D31, d, H=0, C; float32 T[d][256][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```