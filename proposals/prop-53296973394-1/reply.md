```hypothesis
Family: label-dft-linear. The anomaly types (spike, level shift, frequency change) have distinct spectral signatures. A fixed DFT front-end extracts 33 frequency magnitudes, then a small logistic regression (66 weights) classifies. This should beat label-linear because it uses domain-appropriate features (frequency domain) with far fewer parameters, giving higher accuracy at lower CPU cost. If dev accuracy does not exceed label-linear by at least 0.5%, the spectral features are insufficient.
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


def dft_magnitudes(x):
    N = 64
    mags = np.zeros(33, dtype=np.float64)
    for k in range(33):
        re = 0.0
        im = 0.0
        for n in range(N):
            angle = -2 * math.pi * k * n / N
            re += x[n] * math.cos(angle)
            im += x[n] * math.sin(angle)
        mags[k] = math.sqrt(re * re + im * im)
    return mags.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    C = card["classes"]

    X_float = (X_bytes.astype(np.float64) / 255.0) * 8.0 - 4.0

    Z = np.zeros((n, 33), dtype=np.float32)
    for i in range(n):
        Z[i] = dft_magnitudes(X_float[i])

    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    W = np.zeros((C, 33), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            grad_W = grad_logits.T @ z + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x44465431
    out = struct.pack("<3i", magic, 33, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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

static void dft_magnitudes(const float *x, float *mags) {
    const int N = 64;
    for (int k = 0; k <= 32; k++) {
        double re = 0.0, im = 0.0;
        for (int n = 0; n < N; n++) {
            double angle = -2.0 * M_PI * k * n / N;
            re += x[n] * cos(angle);
            im += x[n] * sin(angle);
        }
        mags[k] = (float)sqrt(re * re + im * im);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wbuf;
    uint32_t magic = hdr[0];
    int num_features = hdr[1];
    int num_classes = hdr[2];
    if (magic != 0x44465431 || num_features != 33 || num_classes != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    float *mu = (float *)(hdr + 3);
    float *sd = mu + 33;
    float *W = sd + 33;
    float *b = W + 2 * 33;
    long expected = 12 + 33 * 4 + 33 * 4 + 2 * 33 * 4 + 2 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float mags[33];
    float z[33];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        dft_magnitudes(xf, mags);
        for (int j = 0; j < 33; j++) {
            z[j] = (mags[j] - mu[j]) / sd[j];
        }
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 33; j++) {
                sum += z[j] * W[c * 33 + j];
            }
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```