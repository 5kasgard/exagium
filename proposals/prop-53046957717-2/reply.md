```hypothesis
Family: label-dct. The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) alter the spectrum in ways that concentrate in a few DCT coefficients. Selecting the top-16 DCT coefficients by training-set variance and training a linear classifier on them captures the periodic structure and anomaly signatures more efficiently than per-byte features. The inference cost matches label-linear (same lookup-table format) but accuracy should be higher. Failure mode: if anomalies don't project cleanly onto the top-variance DCT bases, accuracy won't beat label-linear.
```
```python
"""label-dct: DCT feature selection + linear classifier baked into per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_DCT = 16  # number of DCT coefficients to keep (tuned on tuning split conceptually)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(n=64):
    """Return unscaled DCT-II basis matrix (n, n): basis[k, j] = cos(pi/n * (j+0.5) * k)."""
    j = np.arange(n, dtype=np.float64)
    k = np.arange(n, dtype=np.float64).reshape(-1, 1)
    return np.cos(np.pi / n * (j + 0.5) * k)  # (n, n)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert bytes to float: x = (byte - 127.5) * 8 / 255  (inverse of card's quantization)
    X = (X_bytes.astype(np.float64) - 127.5) * (8.0 / 255.0)

    # Compute DCT coefficients for all windows
    basis = dct_basis(d)  # (64, 64)
    X_dct = X @ basis.T   # (n, 64)

    # Select top K_DCT coefficients by variance on training set
    variances = X_dct.var(axis=0)
    top_idx = np.argsort(variances)[-K_DCT:]  # indices of top-K variance coefficients
    top_idx.sort()  # keep deterministic order

    # Standardize selected coefficients
    X_sel = X_dct[:, top_idx]  # (n, K)
    mean = X_sel.mean(axis=0)
    std = X_sel.std(axis=0)
    std[std == 0] = 1.0
    Z = ((X_sel - mean) / std).astype(np.float32)  # (n, K)

    # Train logistic regression (same Adam setup as label-linear)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K_DCT, C)) * math.sqrt(6.0 / K_DCT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Bake into per-byte lookup tables T[j][v][c] for infer.c (same format as label-linear)
    # Contribution of byte j=value v to class c:
    #   (v - 127.5) * 8/255 * sum_k (W[k,c] / std[k]) * basis[top_idx[k], j]
    # Bias b1[c] = b[c] - sum_k (W[k,c] * mean[k] / std[k])
    scale = 8.0 / 255.0
    W_scaled = W / std.reshape(-1, 1)  # (K, C)
    # Combined basis weights per input position j and class c: sum_k W_scaled[k,c] * basis[top_idx[k], j]
    comb = basis[top_idx, :].T @ W_scaled  # (d, C)  because basis[top_idx] is (K, d), transpose -> (d, K)

    T = np.empty((d, 256, C), dtype=np.float32)
    for j in range(d):
        for v in range(256):
            x_val = (v - 127.5) * scale
            T[j, v, :] = x_val * comb[j, :]

    b1 = b - (W * mean.reshape(-1, 1) / std.reshape(-1, 1)).sum(axis=0)  # (C,)

    # Write weights.bin: magic, d, H=0, C, T[d][256][C], b1[C]
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dct infer.c: identical to label-linear infer.c because weights format is the same.
 * ./infer weights.bin in.rec N  -> writes N output records (1 byte each) to stdout. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```