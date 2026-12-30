```hypothesis
Family: dctlin (DCT features + linear classifier). Normal windows are noisy sinusoids, so their energy concentrates in low-frequency DCT coefficients. Anomalies (spikes, level shifts, frequency changes) perturb this spectrum in ways a linear classifier on the first 16 DCT coefficients can separate. The model uses ~1K multiply-adds per window (64×16 basis projection + 16×2 classification), so it should beat label-linear (0.9695) at similar or lower cost. Failure: dev accuracy ≤ 0.9695 or instructions/item >> label-linear.
```
```python
import json, math, struct, sys

import numpy as np

K = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(N, K):
    n = np.arange(N, dtype=np.float32)
    k = np.arange(K, dtype=np.float32)[:, None]
    basis = np.cos(np.pi * k * (n + 0.5) / N).astype(np.float32)
    scale = np.ones(K, dtype=np.float32)
    scale[0] = np.sqrt(1.0 / N)
    scale[1:] = np.sqrt(2.0 / N)
    basis *= scale[:, None]
    return basis


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    basis = dct_basis(d, K)
    X_feat = X_float @ basis.T

    feat_mean = X_feat[train_idx].mean(axis=0)
    feat_std = X_feat[train_idx].std(axis=0) + 1e-8
    X_norm = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    X_tr = X_norm[train_idx]
    y_tr = y[train_idx]
    X_val = X_norm[val_idx]
    y_val = y[val_idx]
    n_tr = len(train_idx)

    def softmax_grad(Z, yy):
        Z = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_val_acc = 0
    best_params = None
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))

    for epoch in range(max_epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_tr[idx], y_tr[idx]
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        val_logits = X_val @ W + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [W.copy(), b.copy()]

    W, b = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [W, b]]
    t = 0
    X_all = X_norm
    y_all = y
    n_all = n
    for epoch in range(max_epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_all[idx], y_all[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip([W, b], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x4443544C
    out = struct.pack("<4i", magic, d, K, C)
    out += basis.astype("<f4").tobytes()
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4443544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }

    const float *basis = (const float *)(hd + 4);
    const float *feat_mean = basis + (long)K * d;
    const float *feat_std = feat_mean + K;
    const float *W = feat_std + K;
    const float *b = W + (long)K * C;

    long expected = 16 + 4L * ((long)K * d + K + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    float *x_float = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_float[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        for (int k_idx = 0; k_idx < K; k_idx++) {
            float sum = 0.0f;
            const float *brow = basis + (long)k_idx * d;
            for (int j = 0; j < d; j++) {
                sum += x_float[j] * brow[j];
            }
            feat[k_idx] = (sum - feat_mean[k_idx]) / feat_std[k_idx];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int k_idx = 0; k_idx < K; k_idx++) {
                sum += feat[k_idx] * W[(long)k_idx * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```