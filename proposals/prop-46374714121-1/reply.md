```hypothesis
Local quadratic features capture stroke continuity in handwritten digits by adding products of adjacent
z-scored pixels (horizontal and vertical pairs). This adds only 112 features to the 64 linear ones,
keeping inference fast (~3k FLOPs/item) while modeling local curvature that linear models miss.
Expected to beat label-linear (0.9613) and approach label-mlp16 (0.9770) at lower cost.
Failure: dev accuracy ≤ 0.962 or Ir/item > 10000.
```
```python
"""Local quadratic family for ordinal byte inputs: linear + adjacent pairwise products.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights: magic 0x4C514431, d, F, C; float32 mean[d], inv_std[d], W[F][C], b[C] (F = d + 2*d - 8 - 8 = 176 for 8x8)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
IMG_H, IMG_W = 8, 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_pairwise_indices(d, h, w):
    """Return list of (i,j) pairs for horizontal and vertical neighbors."""
    pairs = []
    for r in range(h):
        for c in range(w):
            idx = r * w + c
            if c + 1 < w:  # horizontal right
                pairs.append((idx, idx + 1))
            if r + 1 < h:  # vertical down
                pairs.append((idx, idx + w))
    return pairs


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == IMG_H * IMG_W
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Z-score per pixel (ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # Pairwise features: horizontal + vertical adjacent products
    pairs = build_pairwise_indices(d, IMG_H, IMG_W)
    P = np.empty((n, len(pairs)), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        P[:, k] = Z[:, i] * Z[:, j]

    # Combined features: [linear | pairwise]
    F_lin = d
    F_pair = len(pairs)
    F = F_lin + F_pair
    Feat = np.concatenate([Z, P], axis=1)  # (n, F)

    # Init weights
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(Feat_b, y_b, W, b):
        S = Feat_b @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y_b)), y_b] -= 1.0
        return (P / len(y_b)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Feat_b, y_b = Feat[idx], y[idx]
            G = softmax_grad(Feat_b, y_b, W, b)
            grad_W = Feat_b.T @ G + L2 * W
            grad_b = G.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    inv_sd = (1.0 / sd).astype(np.float32)
    mu_f32 = mu.astype(np.float32)
    out = struct.pack("<4i", 0x4C514431, d, F, C)
    out += mu_f32.tobytes() + inv_sd.tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Local quadratic classifier: linear + adjacent pairwise products.
 * ./infer weights.bin in.rec N
 * Weights: magic 0x4C514431, d, F, C; float32 mean[d], inv_std[d], W[F][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x4C514431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *W = inv_std + d;
    const float *b = W + (long)F * C;
    long expected = 16 + 4L * (2L * d + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // linear features
        memcpy(feat, z, d * sizeof(float));

        // pairwise: horizontal (right) then vertical (down)
        int fidx = d;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                int idx = r * 8 + c;
                if (c + 1 < 8) {
                    feat[fidx++] = z[idx] * z[idx + 1];
                }
                if (r + 1 < 8) {
                    feat[fidx++] = z[idx] * z[idx + 8];
                }
            }
        }
        if (fidx != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        // scores = feat @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float fv = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wf[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```