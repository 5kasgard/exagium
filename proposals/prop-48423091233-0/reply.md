```hypothesis
Family: label-quadlocal (logistic regression on 64 normalized pixels + 56 horizontal + 56 vertical adjacent pairwise products = 176 features). Why: Optdigits 8x8 strokes exhibit local co-occurrences (edges, corners) that linear pixels miss; explicit adjacent products capture this with minimal parameters (1760 weights) and 3× linear compute. Failure: Dev accuracy ≤ 0.965 (does not meaningfully beat label-linear's 0.9613), showing quadratic local features insufficient without learned representations.
```
```python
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    rng = np.random.default_rng(SEED)
    n = X_bytes.shape[0]

    # Per-pixel mean/std on full training set
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # Quadratic local features: 64 linear + 56 horiz + 56 vert = 176
    horiz_idx = [(r * 8 + c, r * 8 + c + 1) for r in range(8) for c in range(7)]
    vert_idx = [(r * 8 + c, (r + 1) * 8 + c) for r in range(7) for c in range(8)]
    n_feat = 64 + len(horiz_idx) + len(vert_idx)  # 176

    Z = np.zeros((n, n_feat), dtype=np.float32)
    Z[:, :64] = X_norm
    for i, (a, b) in enumerate(horiz_idx):
        Z[:, 64 + i] = X_norm[:, a] * X_norm[:, b]
    for i, (a, b) in enumerate(vert_idx):
        Z[:, 64 + len(horiz_idx) + i] = X_norm[:, a] * X_norm[:, b]

    # Logistic regression with Adam
    W = np.zeros((n_feat, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)

            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)

            t += 1
            m_W = 0.9 * m_W + 0.1 * gW
            v_W = 0.999 * v_W + 0.001 * gW * gW
            m_W_hat = m_W / (1 - 0.9 ** t)
            v_W_hat = v_W / (1 - 0.999 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + 1e-8)

            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # Export: magic 0x514C4C31 ("QLL1"), d, n_feat, C, mean[d], std[d], W[n_feat*C], b[C]
    magic = 0x514C4C31
    out = struct.pack("<4i", magic, d, n_feat, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x514C4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || n_feat != 176 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)n_feat * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 4);
    float *std = mean + d;
    float *W = std + d;
    float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *scores = malloc(sizeof(float) * C);

    int horiz_a[56], horiz_b[56], vert_a[56], vert_b[56];
    int hi = 0, vi = 0;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 7; c++) {
            horiz_a[hi] = r * 8 + c;
            horiz_b[hi] = r * 8 + c + 1;
            hi++;
        }
    }
    for (int r = 0; r < 7; r++) {
        for (int c = 0; c < 8; c++) {
            vert_a[vi] = r * 8 + c;
            vert_b[vi] = (r + 1) * 8 + c;
            vi++;
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int p = 0; p < 56; p++) {
            feat[64 + p] = feat[horiz_a[p]] * feat[horiz_b[p]];
        }
        for (int p = 0; p < 56; p++) {
            feat[64 + 56 + p] = feat[vert_a[p]] * feat[vert_b[p]];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float fv = feat[f];
            if (fv == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```