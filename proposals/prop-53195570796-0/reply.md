```hypothesis
Family: label-haar. Anomalies (spike, level shift, frequency change) are sparse in the Haar wavelet domain. A linear classifier on 64 Haar coefficients (computed from the 64-byte window) should separate classes better than label-linear's per-byte z-scored logistic regression, at similar CPU cost (64*2 MACs + 64*3 FLOPs for the transform). If dev accuracy does not exceed label-linear, the anomalies are not more separable in the wavelet domain or the linear model on raw bytes is already optimal.
```

```python
"""label-haar: Haar wavelet features + linear classifier for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x48414152, d=64, H=0, C=2; float32 W[64][2], b[2]."""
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


def haar_transform(x):
    """In-place Haar wavelet transform (length power of two)."""
    x = x.copy()
    n = len(x)
    length = n
    while length > 1:
        half = length // 2
        for i in range(half):
            avg = (x[2*i] + x[2*i+1]) * 0.5
            diff = (x[2*i] - x[2*i+1]) * 0.5
            x[i] = avg
            x[i+half] = diff
        length = half
    return x


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Convert bytes to zero-centered float (quantization: (x+4)/8*255 -> x = byte/255*8 - 4)
    # Zero at byte=128. Use float32 for exact match with inference.
    Xf = (X_bytes.astype(np.float32) - 128.0)

    # Compute Haar coefficients for each sample
    Z = np.array([haar_transform(row) for row in Xf], dtype=np.float32)  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Linear model: W (64, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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

    # Write weights.bin
    magic = 0x48414152  # 'HAAR' little-endian
    out = struct.pack("<4i", magic, d, 0, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-haar inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x48414152, d=64, H=0, C=2; float32 W[64][2], b[2]. */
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

/* In-place Haar wavelet transform for 64 floats (length power of two). */
static void haar_transform(float *a) {
    int length = 64;
    while (length > 1) {
        int half = length >> 1;
        for (int i = 0; i < half; i++) {
            float avg = (a[2*i] + a[2*i+1]) * 0.5f;
            float diff = (a[2*i] - a[2*i+1]) * 0.5f;
            a[i] = avg;
            a[i+half] = diff;
        }
        length = half;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48414152) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float coeffs[64];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Convert bytes to centered float */
        for (int j = 0; j < d; j++) coeffs[j] = (float)xi[j] - 128.0f;
        /* Haar transform */
        haar_transform(coeffs);
        /* Linear classification */
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < d; j++) {
            scores[0] += coeffs[j] * W[j * C + 0];
            scores[1] += coeffs[j] * W[j * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```