```hypothesis
Family: label-dct-mlp. The anomaly windows are noisy sinusoids; DCT concentrates the periodic signal into few low-frequency coefficients while anomalies (spikes, level shifts, frequency changes) produce distinct high-frequency or residual patterns. A small MLP on the first 16 DCT coefficients should capture these better than per-position linear models. If dev accuracy does not beat label-linear, it suggests per-position z-scored features already suffice or that DCT loses critical phase information for spike localization.
```
```python
import json, math, struct, sys

import numpy as np

K = 16
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(K, N):
    n = np.arange(N) + 0.5
    k = np.arange(K)[:, None]
    return np.cos(np.pi * k * n / N).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N = card["input"]["bytes"]

    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    DCT = dct_matrix(K, N)
    X_dct = X_float @ DCT.T

    mean = X_dct.mean(axis=0)
    std = X_dct.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_dct - mean) / std

    n, k = X_norm.shape
    rng = np.random.default_rng(SEED)

    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X_norm[idx], y[idx]
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            g_h = g @ W2.T
            g_h[h <= 0] = 0
            grads = [
                x.T @ g_h + L2 * W1,
                g_h.sum(0),
                h_relu.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x31544344
    out = struct.pack("<5i", magic, K, H, C, N)
    out += DCT.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x31544344) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3], N_in = hd[4];
    if (N_in != 64) { fprintf(stderr, "expected 64-byte input\n"); return 3; }
    long expected = 20 + 4L * (K * N_in + K + K + K * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *DCT = p; p += K * N_in;
    const float *mean = p; p += K;
    const float *std = p; p += K;
    const float *W1 = p; p += K * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *coeff = malloc(sizeof(float) * K);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_in) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_in); return 3; }

        float xf[64];
        for (int j = 0; j < N_in; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        for (int c = 0; c < K; c++) {
            float sum = 0.0f;
            const float *row = DCT + c * N_in;
            for (int j = 0; j < N_in; j++) {
                sum += xf[j] * row[j];
            }
            coeff[c] = (sum - mean[c]) / std[c];
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int c = 0; c < K; c++) {
                sum += coeff[c] * W1[c * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```