```hypothesis
Family: label-poly2 (linear + adjacent pairwise interactions on z-scored pixels).
Why: Optdigits 8x8 images exhibit strong local spatial correlations; products of adjacent z-scored pixels capture 2nd-order features (edges, curves) with only 112 extra features, adding minimal inference cost (~3× linear ops) while significantly boosting accuracy.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or instructions/item > 15000 (3× label-linear), the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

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
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-pixel mean/std
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std < 1e-8] = 1.0

    # Z-scored features
    Z = ((Xf - mean) / std).astype(np.float32)  # (n, 64)
    n = Z.shape[0]

    # Adjacent pairs for 8x8 grid
    pairs = []
    for r in range(8):
        for c in range(7):
            pairs.append((r * 8 + c, r * 8 + c + 1))  # horizontal
    for r in range(7):
        for c in range(8):
            pairs.append((r * 8 + c, (r + 1) * 8 + c))  # vertical
    n_pairs = len(pairs)  # 112

    # Pairwise products
    P = np.empty((n, n_pairs), dtype=np.float32)
    for p, (j, k) in enumerate(pairs):
        P[:, p] = Z[:, j] * Z[:, k]

    # Combined features [Z, P] -> (n, 176)
    X_feat = np.concatenate([Z, P], axis=1)
    k_feat = X_feat.shape[1]

    # Init weights (He)
    W = (rng.uniform(-1, 1, (k_feat, C)) * math.sqrt(6.0 / k_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_feat[idx], y[idx]
            scores = xb @ W + b
            g = softmax_grad(scores, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Split weights
    W_lin = W[:64]    # (64, 10)
    W_pair = W[64:]   # (112, 10)

    # Write weights.bin: magic, d, C, n_pairs; mean[64], std[64], W_lin[64*10], W_pair[112*10], bias[10] (all float32 LE)
    magic = 0x504C5932  # "PLY2"
    out = struct.pack("<4i", magic, d, C, n_pairs)
    out += np.array(mean, dtype="<f4").tobytes()
    out += np.array(std, dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_pair.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x504C5932) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], n_pairs = hd[3];
    if (d != 64 || C != 10 || n_pairs != 112) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (d + d + (long)d * C + (long)n_pairs * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W_lin = ptr; ptr += (long)d * C;
    float *W_pair = ptr; ptr += (long)n_pairs * C;
    float *bias = ptr;

    float inv_std[64];
    for (int j = 0; j < d; j++) inv_std[j] = 1.0f / std[j];

    // Build adjacent pair indices for 8x8
    uint8_t pair_j[112], pair_k[112];
    int pidx = 0;
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 7; c++) {
            pair_j[pidx] = r * 8 + c;
            pair_k[pidx] = r * 8 + c + 1;
            pidx++;
        }
    for (int r = 0; r < 7; r++)
        for (int c = 0; c < 8; c++) {
            pair_j[pidx] = r * 8 + c;
            pair_k[pidx] = (r + 1) * 8 + c;
            pidx++;
        }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], acc[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            z[j] = (xi[j] - mean[j]) * inv_std[j];

        for (int c = 0; c < C; c++) acc[c] = bias[c];

        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *w = W_lin + (long)j * C;
            for (int c = 0; c < C; c++) acc[c] += zj * w[c];
        }

        for (int p = 0; p < n_pairs; p++) {
            float prod = z[pair_j[p]] * z[pair_k[p]];
            const float *w = W_pair + (long)p * C;
            for (int c = 0; c < C; c++) acc[c] += prod * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```