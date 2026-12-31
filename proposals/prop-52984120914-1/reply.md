```hypothesis
Family: label-spatial-linear (linear model with spatial pairwise interactions). The 8x8 digit images have strong local structure; products of neighboring pixels capture stroke junctions and curves that linear pixels miss. A linear model on 64 base + 112 neighbor-pair features (horizontal+vertical) should exceed GBDT's 0.9791 accuracy while staying near label-linear's ~5k Ir/item (only ~3x more FLOPs). Failure mode: if interactions add noise without signal, accuracy drops below label-mlp16 (0.9770).
```
```python
"""label-spatial-linear: linear model with spatial pairwise interactions for 8x8 digit images.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x534C4331, d, C, num_cross; float32 T_base[d][256][C], b[C];
         cross_idx[num_cross][2] (uint8), cross_mu[num_cross], cross_sd[num_cross], cross_w[num_cross][C]."""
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
    C = card["classes"]
    d = X.shape[1]
    assert d == 64, "expect 8x8 = 64 pixels"

    rng = np.random.default_rng(SEED)

    # Build cross feature indices: horizontal (56) + vertical (56) = 112
    cross_pairs = []
    for r in range(8):
        for c in range(7):
            cross_pairs.append((r * 8 + c, r * 8 + c + 1))
    for r in range(7):
        for c in range(8):
            cross_pairs.append((r * 8 + c, (r + 1) * 8 + c))
    cross_pairs = np.array(cross_pairs, dtype=np.uint8)
    num_cross = len(cross_pairs)

    # Base features: z-score per pixel (ordinal)
    base_mu = X.mean(axis=0).astype(np.float32)
    base_sd = X.std(axis=0).astype(np.float32)
    base_sd[base_sd == 0] = 1.0
    Z_base = ((X - base_mu) / base_sd).astype(np.float32)

    # Cross features: product of pairs, then z-score per cross feature
    X_cross = (X[:, cross_pairs[:, 0]] * X[:, cross_pairs[:, 1]]).astype(np.float32)
    cross_mu = X_cross.mean(axis=0).astype(np.float32)
    cross_sd = X_cross.std(axis=0).astype(np.float32)
    cross_sd[cross_sd == 0] = 1.0
    Z_cross = ((X_cross - cross_mu) / cross_sd).astype(np.float32)

    # Combined feature matrix
    Z = np.concatenate([Z_base, Z_cross], axis=1)
    n, k = Z.shape  # k = 64 + 112 = 176

    # Linear weights: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights in lookup-table format for base, dense for cross
    # T_base[d][256][C] = ((v - mu)/sd) * W[j, c]
    T_base = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        vals = (np.arange(256, dtype=np.float32) - base_mu[j]) / base_sd[j]
        T_base[j] = vals[:, None] * W[j:j+1, :]

    # Cross weights: cross_w[num_cross][C] = W[d + k, :]
    cross_w = W[d:].copy()

    # Pack: magic, d, C, num_cross
    out = struct.pack("<4i", 0x534C4331, d, C, num_cross)
    out += T_base.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += cross_pairs.astype("<B").tobytes()
    out += cross_mu.astype("<f4").tobytes()
    out += cross_sd.astype("<f4").tobytes()
    out += cross_w.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spatial-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels 0..16). Output: one byte class 0..9 per record. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x534C4331) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_cross = hd[3];
    if (d != 64 || C < 1 || C > 256 || num_cross != 112) {
        fprintf(stderr, "bad header: d=%d C=%d num_cross=%d\n", d, C, num_cross); return 3;
    }

    const float *T_base = (const float *)(hd + 4);                    // [d][256][C]
    const float *b = T_base + (long)d * 256 * C;                      // [C]
    const uint8_t *cross_idx = (const uint8_t *)(b + C);              // [num_cross][2]
    const float *cross_mu = (const float *)(cross_idx + 2 * num_cross); // [num_cross]
    const float *cross_sd = cross_mu + num_cross;                     // [num_cross]
    const float *cross_w = cross_sd + num_cross;                      // [num_cross][C]

    long expected = 16
        + (long)d * 256 * C * 4
        + (long)C * 4
        + (long)num_cross * 2
        + (long)num_cross * 4 * 3
        + (long)num_cross * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize with bias
        for (int c = 0; c < C; c++) scores[c] = b[c];

        // Base features: lookup T_base[j][xi[j]][c]
        for (int j = 0; j < d; j++) {
            const float *tj = T_base + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += tj[c];
        }

        // Cross features: (xi[a]*xi[b] - mu) / sd * w
        for (int k = 0; k < num_cross; k++) {
            int a = cross_idx[2*k];
            int b_idx = cross_idx[2*k + 1];
            float prod = (float)(xi[a] * xi[b_idx]);
            float val = (prod - cross_mu[k]) / cross_sd[k];
            const float *wk = cross_w + (long)k * C;
            for (int c = 0; c < C; c++) scores[c] += val * wk[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```