```hypothesis
Family: label-dct. The 64-sample windows are quantized noisy sinusoids; a DCT concentrates the periodic signal into few low-frequency coefficients while anomalies (spikes, level shifts, frequency changes) spread energy across higher coefficients. A linear classifier on the first K DCT coefficients captures the sinusoidal structure and anomalies more efficiently than per-sample linear models, with only 64*K multiply-adds per window. Failure mode: if anomalies are too localized or quantization noise dominates the spectral representation, raw-byte linear may match or beat it.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [8, 16, 32, 64]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct_matrix(K, N, dtype=np.float32):
    n = np.arange(N, dtype=np.float64) + 0.5
    k = np.arange(K, dtype=np.float64).reshape(-1, 1)
    M = np.cos(np.pi * k * n / N)
    return M.astype(dtype)

def train_logistic(Z, y, K, C, rng, epochs, batch_size, lr, l2):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    n = X_float.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X_float[:train_size], X_float[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    best_K = CANDIDATE_K[0]
    best_acc = -1.0

    for K in CANDIDATE_K:
        DCT = dct_matrix(K, d, dtype=np.float32)
        Z_train = X_train @ DCT.T
        Z_tune = X_tune @ DCT.T

        rng = np.random.default_rng(SEED + K)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
        W, b = train_logistic(Z_train, y_train, K, C, rng, epochs, BATCH, LR, L2)

        scores = Z_tune @ W + b
        preds = scores.argmax(axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_K = K

    DCT = dct_matrix(best_K, d, dtype=np.float32)
    Z_all = X_float @ DCT.T
    rng = np.random.default_rng(SEED + best_K)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = train_logistic(Z_all, y, best_K, C, rng, epochs, BATCH, LR, L2)

    magic = 0x44435431  # "DCT1"
    out = struct.pack("<4i", magic, d, best_K, C)
    out += DCT.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *DCT = (const float *)(hd + 4);
    const float *W = DCT + (long)K * d;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *dct_row = DCT + (long)kk * d;
            for (int n = 0; n < d; n++) {
                float x_val = (xi[n] / 255.0f) * 8.0f - 4.0f;
                sum += x_val * dct_row[n];
            }
            acc[kk] = sum;
        }

        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int kk = 0; kk < K; kk++) {
                s += acc[kk] * W[(long)kk * C + c];
            }
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc);
    free(scores);
    return 0;
}
```