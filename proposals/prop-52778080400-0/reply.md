```hypothesis
Family: label-dct. Anomalies (spike, level shift, frequency change) in short sinusoids are spectrally sparse; a linear classifier on the first 16 orthonormal DCT coefficients captures them with far fewer parameters than per-byte tables. We select K on the tuning split (last 20% of train.in). If dev accuracy does not reach ~0.98 at <10k instructions/item, the approach fails.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [8, 16, 32]  # tuned on validation split
MAGIC = 0x44435401  # "DCT\1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct_matrix(n):
    """Orthonormal DCT-II matrix (n x n)."""
    k = np.arange(n).reshape(-1, 1)
    n_idx = np.arange(n).reshape(1, -1)
    D = np.cos(math.pi * k * (n_idx + 0.5) / n)
    D[0] = 1.0 / math.sqrt(n)
    D[1:] *= math.sqrt(2.0 / n)
    return D.astype(np.float32)

def dequantize(bytes_arr):
    """bytes (0..255) -> float approx original signal."""
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)

def train_logreg(X, y, C, rng):
    n, k = X.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # dequantize
    X = dequantize(X_bytes)

    # DCT matrix
    D = dct_matrix(d)  # (64,64)

    # validation split (last 20%)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_K, best_acc = 16, -1.0
    for K in K_CHOICES:
        D_K = D[:K]  # (K,64)
        Z_tr = X_tr @ D_K.T
        Z_val = X_val @ D_K.T
        # normalize per feature on training set
        mu = Z_tr.mean(axis=0)
        sd = Z_tr.std(axis=0) + 1e-8
        Z_tr_n = (Z_tr - mu) / sd
        Z_val_n = (Z_val - mu) / sd
        W, b = train_logreg(Z_tr_n, y_tr, C, rng)
        logits = Z_val_n @ W + b
        pred = logits.argmax(axis=1)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on all data with best_K
    D_K = D[:best_K]
    Z = X @ D_K.T
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0) + 1e-8
    Z_n = (Z - mu) / sd
    W, b = train_logreg(Z_n, y, C, rng)

    # Fold normalization into weights: logits = (Z * 1/sd - mu/sd) @ W + b
    # Let W_adj = W / sd (broadcast), b_adj = b - (mu/sd) @ W
    inv_sd = 1.0 / sd
    W_adj = W * inv_sd[:, None]
    b_adj = b - (mu * inv_sd) @ W

    # Dequantization + DCT folded into M and dc_bias:
    # x = a * q + b_const, a=8/255, b_const=-4
    # Z = D_K @ x = a * D_K @ q + b_const * D_K @ 1
    # D_K @ 1 = [sqrt(64), 0, ...] because first row is 1/sqrt(64)
    a = 8.0 / 255.0
    b_const = -4.0
    M = a * D_K  # (K,64)
    dc_bias = np.zeros(best_K, np.float32)
    dc_bias[0] = b_const * math.sqrt(64.0)

    # Write weights.bin
    # Header: magic, K, d, C
    # Then M (K*d), dc_bias (K), W_adj (K*C), b_adj (C) all float32 little-endian
    out = struct.pack("<4i", MAGIC, best_K, d, C)
    out += M.astype("<f4").tobytes()
    out += dc_bias.astype("<f4").tobytes()
    out += W_adj.astype("<f4").tobytes()
    out += b_adj.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x44435401) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], d = hd[2], C = hd[3];
    if (C != 2 || d != 64 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)K * d + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *M = (const float *)(wb + 16);
    const float *dc_bias = M + (long)K * d;
    const float *W_adj = dc_bias + K;
    const float *b_adj = W_adj + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // feat = M @ xi + dc_bias
        for (int u = 0; u < K; u++) {
            float sum = dc_bias[u];
            const float *row = M + (long)u * d;
            for (int j = 0; j < d; j++) {
                sum += row[j] * xi[j];
            }
            feat[u] = sum;
        }

        // logits = feat @ W_adj + b_adj
        for (int c = 0; c < C; c++) logits[c] = b_adj[c];
        for (int u = 0; u < K; u++) {
            float fu = feat[u];
            for (int c = 0; c < C; c++) logits[c] += fu * W_adj[(long)u * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```