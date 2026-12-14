```hypothesis
Family: label-spatial (linear model with hand-crafted spatial features).
Why: optdigits are 8x8 images; adding local gradients (56 horizontal + 56 vertical differences) and 2x2 block sums (16 features) to the 64 raw pixels gives 192 features that capture stroke orientation and thickness. A linear model on these expanded features should exceed label-linear's 96.1% with only ~3x the FLOPs (still far below MLP cost).
Failure signal: dev accuracy ≤ 0.962 or inference cost ≥ 20000 Ir/item.
```
```python
"""label-spatial: linear model on 8x8 image with gradient and block features.
python3 -s -P train.py card.json train.in train.key weights.bin
Expands 64 pixels to 192 features (orig + hgrad + vgrad + 2x2 blocks), z-scores each feature,
trains logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100).
Weights format: magic 0x54415053, n_orig, n_feat, n_classes; float32 mean[n_feat], std[n_feat], W[n_feat][n_classes], b[n_classes]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54415053  # 'SPAT' little-endian
N_ORIG = 64
N_HGRAD = 56
N_VGRAD = 56
N_BLOCK = 16
N_FEAT = N_ORIG + N_HGRAD + N_VGRAD + N_BLOCK  # 192


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(X_raw):
    """X_raw: (n, 64) uint8 -> (n, 192) float32"""
    n = X_raw.shape[0]
    X = X_raw.astype(np.float32)
    out = np.empty((n, N_FEAT), dtype=np.float32)
    # original pixels
    out[:, :N_ORIG] = X
    # reshape to 8x8
    img = X.reshape(n, 8, 8)
    # horizontal gradients: 8 rows x 7 diffs
    hgrad = img[:, :, 1:] - img[:, :, :-1]  # (n, 8, 7)
    out[:, N_ORIG:N_ORIG + N_HGRAD] = hgrad.reshape(n, N_HGRAD)
    # vertical gradients: 7 rows x 8 diffs
    vgrad = img[:, 1:, :] - img[:, :-1, :]  # (n, 7, 8)
    out[:, N_ORIG + N_HGRAD:N_ORIG + N_HGRAD + N_VGRAD] = vgrad.reshape(n, N_VGRAD)
    # 2x2 block sums: 4x4 blocks
    block = (img[:, 0::2, 0::2] + img[:, 0::2, 1::2] +
             img[:, 1::2, 0::2] + img[:, 1::2, 1::2])  # (n, 4, 4)
    out[:, -N_BLOCK:] = block.reshape(n, N_BLOCK)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_raw.shape[1] == N_ORIG

    # expand and normalize
    X_exp = expand(X_raw)
    mean = X_exp.mean(axis=0)
    std = X_exp.std(axis=0)
    std[std == 0] = 1.0
    Z = ((X_exp - mean) / std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<4I", MAGIC, N_ORIG, N_FEAT, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spatial infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: one byte class 0..9.
 * Weights: magic 0x54415053, n_orig, n_feat, n_classes; float32 mean[n_feat], std[n_feat], W[n_feat][n_classes], b[n_classes]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54415053) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_orig = hd[1], n_feat = hd[2], n_classes = hd[3];
    if (n_orig != 64 || n_feat != 192 || n_classes != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)n_feat * 4 * 2 + (size_t)n_feat * n_classes * 4 + (size_t)n_classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + n_feat;
    const float *W    = std + n_feat;
    const float *b    = W + (size_t)n_feat * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *score = malloc(sizeof(float) * n_classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_orig) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_orig); return 3; }

        // original pixels (0..16) -> float
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];

        // horizontal gradients: 8 rows x 7
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int idx = 64 + r * 7 + c;
                feat[idx] = (float)xi[r * 8 + c + 1] - (float)xi[r * 8 + c];
            }
        }
        // vertical gradients: 7 rows x 8
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int idx = 64 + 56 + r * 8 + c;
                feat[idx] = (float)xi[(r + 1) * 8 + c] - (float)xi[r * 8 + c];
            }
        }
        // 2x2 block sums: 4x4 blocks
        for (int br = 0; br < 4; br++) {
            for (int bc = 0; bc < 4; bc++) {
                int idx = 64 + 56 + 56 + br * 4 + bc;
                float sum = (float)xi[(br*2)*8 + bc*2] +
                            (float)xi[(br*2)*8 + bc*2 + 1] +
                            (float)xi[(br*2+1)*8 + bc*2] +
                            (float)xi[(br*2+1)*8 + bc*2 + 1];
                feat[idx] = sum;
            }
        }

        // normalize and linear score
        for (int c = 0; c < (int)n_classes; c++) score[c] = b[c];
        for (int f = 0; f < (int)n_feat; f++) {
            float z = (feat[f] - mean[f]) / std[f];
            const float *w = W + (size_t)f * n_classes;
            for (int c = 0; c < (int)n_classes; c++) score[c] += z * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < (int)n_classes; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```