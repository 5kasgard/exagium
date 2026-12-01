```hypothesis
Family: label-fm2 (Factorization Machine, order 2, rank 2).
Why: Adult has strong pairwise interactions (e.g., education × occupation, marital-status × relationship). A rank-2 FM captures all pairwise feature interactions with only 2 extra dimensions per class, adding ~4× the parameters of linear but keeping inference at O(d·C·R) ≈ 56 multiply-adds/item (vs. 28 for linear, 256 for mlp16). If dev accuracy does not exceed label-linear, it means pairwise interactions are either already captured by the linear bins or require higher rank.
```
```python
import json, math, struct, sys

import numpy as np

R = 2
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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    linear_emb = [rng.normal(0, 0.01, (256, C)).astype(np.float32) for _ in range(d)]
    fm_emb = [rng.normal(0, 0.01, (256, C, R)).astype(np.float32) for _ in range(d)]

    linear_m = [np.zeros_like(e) for e in linear_emb]
    linear_v = [np.zeros_like(e) for e in linear_emb]
    fm_m = [np.zeros_like(e) for e in fm_emb]
    fm_v = [np.zeros_like(e) for e in fm_emb]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            logits = np.zeros((B, C), np.float32)
            fm_sum = np.zeros((B, C, R), np.float32)
            fm_sq_sum = np.zeros((B, C, R), np.float32)

            for j in range(d):
                vals = xb[:, j]
                logits += linear_emb[j][vals]
                fm_sum += fm_emb[j][vals]
                fm_sq_sum += fm_emb[j][vals] ** 2

            interaction = 0.5 * np.sum(fm_sum ** 2 - fm_sq_sum, axis=2)
            logits += interaction

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            t += 1
            for j in range(d):
                vals = xb[:, j]

                lin_grad = np.zeros((256, C), np.float32)
                np.add.at(lin_grad, vals, grad_logits)
                lin_grad += L2 * linear_emb[j]
                m, v = linear_m[j], linear_v[j]
                m *= 0.9; m += 0.1 * lin_grad
                v *= 0.999; v += 0.001 * lin_grad * lin_grad
                linear_emb[j] -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

                fm_grad = np.zeros((256, C, R), np.float32)
                for c in range(C):
                    S = fm_sum[:, c]
                    v_j = fm_emb[j][vals, c]
                    g = grad_logits[:, c, None]
                    grad_v = (S - v_j) * g
                    np.add.at(fm_grad[:, c], vals, grad_v)
                fm_grad += L2 * fm_emb[j]
                m, v = fm_m[j], fm_v[j]
                m *= 0.9; m += 0.1 * fm_grad
                v *= 0.999; v += 0.001 * fm_grad * fm_grad
                fm_emb[j] -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x464D3231
    out = struct.pack("<4i", magic, d, C, R)
    for j in range(d):
        out += linear_emb[j].astype("<f4").tobytes()
    for j in range(d):
        out += fm_emb[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], R = hd[3];
    if (C < 1 || C > 256 || R < 1 || R > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * C + 4L * d * 256 * C * R;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear_emb = (const float *)(hd + 4);
    const float *fm_emb = linear_emb + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logits[2] = {0.0f, 0.0f};
        float fm_sum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        float fm_sq_sum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            long base_lin = ((long)j * 256 + val) * C;
            long base_fm = ((long)j * 256 + val) * C * R;
            for (int c = 0; c < C; c++) {
                logits[c] += linear_emb[base_lin + c];
                for (int r = 0; r < R; r++) {
                    float v = fm_emb[base_fm + c * R + r];
                    fm_sum[c][r] += v;
                    fm_sq_sum[c][r] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int r = 0; r < R; r++)
                inter += fm_sum[c][r] * fm_sum[c][r] - fm_sq_sum[c][r];
            logits[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```