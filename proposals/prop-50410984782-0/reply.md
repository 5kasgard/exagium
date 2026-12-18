```hypothesis
Family: label-dct. The input windows are noisy sinusoids; DCT concentrates periodic signal energy into few low-frequency coefficients. Anomalies (spikes, level shifts, frequency changes) perturb specific coefficients, making them more linearly separable than raw samples. A linear model on the first 16 DCT coefficients should capture these perturbations with fewer parameters and lower compute than a full linear model on 64 bytes. Failure: if dev accuracy does not exceed label-linear, the anomalies' signatures are not sufficiently captured by low-frequency DCT coefficients or quantization noise overwhelms the signal.
```

```python
"""label-dct: linear model on first K DCT-II coefficients of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44435431, d, K, C; float32 DCT[K][d], mean[K], std[K], W[K][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 16  # number of DCT coefficients to keep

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
    d = X.shape[1]
    assert d == 64

    # DCT-II matrix (K x d) without normalization; float64 for accuracy
    DCT = np.zeros((K, d), dtype=np.float64)
    for k in range(K):
        for n in range(d):
            DCT[k, n] = math.cos(math.pi / d * (n + 0.5) * k)
    DCT_f32 = DCT.astype(np.float32)

    # Transform: X_float (0..255) -> DCT coefficients
    X_float = X.astype(np.float32)
    Z = X_float @ DCT_f32.T  # (n, K)

    # Standardize per coefficient
    mean = Z.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = Z.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    n, k = Z.shape
    assert k == K

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    magic = 0x44435431  # "DCT1"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += DCT_f32.tobytes()
    out += mean.tobytes()
    out += std.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1).
 * Weights format: magic 0x44435431, d, K, C; float32 DCT[K][d], mean[K], std[K], W[K][C], b[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44435431) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16
        + (size_t)K * d * 4
        + (size_t)K * 4
        + (size_t)K * 4
        + (size_t)K * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *DCT = (const float *)(wb + 16);
    const float *mean = DCT + (size_t)K * d;
    const float *std  = mean + K;
    const float *W    = std + K;
    const float *b    = W + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *coeff = malloc(sizeof(float) * K);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute DCT coefficients: coeff = xi * DCT^T
        for (int ck = 0; ck < K; ck++) {
            float sum = 0.0f;
            const float *row = DCT + (size_t)ck * d;
            for (int n = 0; n < d; n++) sum += xi[n] * row[n];
            coeff[ck] = (sum - mean[ck]) / std[ck];
        }

        // Linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int ck = 0; ck < K; ck++) s += coeff[ck] * W[(size_t)ck * C + c];
            score[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```