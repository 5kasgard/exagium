```hypothesis
We propose "label-linear-grid": a linear model augmented with pairwise interactions between horizontally and vertically adjacent pixels on the 8×8 grid. This captures local spatial structure (strokes, edges) that a purely linear model misses, while adding only 112 multiply‑adds per class at inference. We expect it to surpass label‑linear (0.9613) and approach label‑mlp16 (0.9770) at a similar instruction count. If dev accuracy is below 0.965 the hypothesis fails.
```
```python
"""Linear model with adjacent-pixel interactions for 8x8 grid tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x47524944, d, C, num_inter; float32 bias[C],
T_main[d][256][C], W_inter[num_inter][C], uint8 inter_i[num_inter], inter_j[num_inter]."""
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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64, "Expected 64 input bytes for 8x8 grid"

    # Build interaction pairs: horizontal (56) + vertical (56)
    pairs = []
    for r in range(8):
        for c in range(7):
            pairs.append((r * 8 + c, r * 8 + c + 1))
    for r in range(7):
        for c in range(8):
            pairs.append((r * 8 + c, (r + 1) * 8 + c))
    num_inter = len(pairs)  # 112

    rng = np.random.default_rng(SEED)

    # Compute z‑score stats for main features
    mu_main = X.mean(axis=0).astype(np.float64)
    sd_main = X.std(axis=0).astype(np.float64)
    sd_main[sd_main == 0] = 1.0

    # Compute interaction features on the fly and their stats
    inter_vals = np.empty((X.shape[0], num_inter), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        inter_vals[:, k] = X[:, i].astype(np.float64) * X[:, j].astype(np.float64)
    mu_inter = inter_vals.mean(axis=0)
    sd_inter = inter_vals.std(axis=0)
    sd_inter[sd_inter == 0] = 1.0

    # Build design matrix Z: main (z‑scored) + interactions (z‑scored)
    Z_main = (X.astype(np.float64) - mu_main) / sd_main
    Z_inter = (inter_vals - mu_inter) / sd_inter
    Z = np.concatenate([Z_main, Z_inter], axis=1).astype(np.float32)  # (n, 176)
    n, k = Z.shape
    assert k == 64 + num_inter

    # Initialize weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ G + L2 * W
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

    # Prepare inference weights
    # Main: T_main[j][v][c] = (v - mu_main[j])/sd_main[j] * W[j, c]
    T_main = np.empty((d, 256, C), dtype=np.float32)
    for j in range(d):
        scale = (np.arange(256, dtype=np.float32) - mu_main[j]) / sd_main[j]
        T_main[j] = scale[:, None] * W[j]  # (256, C)

    # Interactions: absorb z‑score into weight and bias
    # contribution = (x_i*x_j - mu)/sd * w = (x_i*x_j) * (w/sd) - (mu/sd)*w
    W_inter = (W[64:] / sd_inter.astype(np.float32)[:, None]).astype(np.float32)  # (112, C)
    bias_adjust = - (mu_inter.astype(np.float32) / sd_inter.astype(np.float32))[:, None] * W[64:]
    b = (b + bias_adjust.sum(axis=0)).astype(np.float32)

    # Write weights file
    magic = 0x47524944  # 'GRID'
    out = struct.pack("<4i", magic, d, C, num_inter)
    out += b.tobytes()
    out += T_main.astype("<f4").tobytes()
    out += W_inter.astype("<f4").tobytes()
    # Store interaction pairs as uint8
    inter_i = np.array([p[0] for p in pairs], dtype=np.uint8)
    inter_j = np.array([p[1] for p in pairs], dtype=np.uint8)
    out += inter_i.tobytes()
    out += inter_j.tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Linear model with adjacent-pixel interactions for 8x8 grid.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x47524944) { fprintf(stderr, "bad magic\n"); return 3; }

    int32_t *hd = (int32_t *)(wb + 4);
    int d = hd[0], C = hd[1], num_inter = hd[2];
    if (d != 64 || C < 1 || C > 256 || num_inter != 112) {
        fprintf(stderr, "bad header: d=%d C=%d num_inter=%d\n", d, C, num_inter); return 3;
    }

    float *bias = (float *)(hd + 3);
    float *T_main = bias + C;
    float *W_inter = T_main + (long)d * 256 * C;
    uint8_t *inter_i = (uint8_t *)(W_inter + (long)num_inter * C);
    uint8_t *inter_j = inter_i + num_inter;

    long expected = 4 + 12 + (long)C * 4 + (long)d * 256 * C * 4 + (long)num_inter * C * 4 + 2 * num_inter;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc, bias, C * sizeof(float));

        // Main features: table lookup
        for (int j = 0; j < d; j++) {
            const float *t = T_main + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        // Interactions: product * weight
        for (int k = 0; k < num_inter; k++) {
            uint8_t a = xi[inter_i[k]];
            uint8_t b = xi[inter_j[k]];
            float prod = (float)a * (float)b;
            const float *w = W_inter + (long)k * C;
            for (int c = 0; c < C; c++) acc[c] += prod * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```