```hypothesis
Family: label-diff-linear — a linear model on first differences (63 features) instead of raw bytes.
Why: The anomalies (spike, level shift, frequency change) are temporal patterns that create distinctive signatures in the derivative of the sinusoid. A linear model on differences captures these directly, while label-linear treats each sample independently. The model is extremely small (≈1 KB weights) and inference is a few hundred FLOPs/item.
Failure signal: If dev accuracy ≤ label-linear, the raw quantized values already encode the anomalies sufficiently (e.g., spikes are outlier bytes) or quantization destroys the differential structure.
```

```python
"""label-diff-linear: linear model on first differences of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x4449464C, int32 d=63, int32 H=0, int32 C=2
  float32 mean[d], std[d], w0[d], w1[d], bias[2]"""
import json, struct, sys
import numpy as np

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
    n, d_raw = X.shape
    assert d_raw == 64
    d = 63  # first differences
    # Compute differences as int16 (range -255..255)
    X_diff = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)  # (n, 63)
    # Use last 20% for tuning split (fixed by file order)
    split = int(n * 0.8)
    # We train on all data with fixed hyperparameters (no tuning needed)
    rng = np.random.default_rng(SEED)
    # Per-position z-scoring
    mean = X_diff.mean(axis=0).astype(np.float32)
    std = X_diff.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X_diff - mean) / std).astype(np.float32)  # (n, 63)
    C = card["classes"]
    # Linear weights: (63, 2), bias: (2,)
    W = np.zeros((d, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, (SAMPLES + n - 1) // n)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)
            # Gradients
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
    # Write weights
    magic = 0x4449464C  # "DIFL"
    out = struct.pack("<4i", magic, d, 0, C)
    out += mean.tobytes() + std.tobytes() + W[:, 0].tobytes() + W[:, 1].tobytes() + b.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x4449464C, d=63, H=0, C=2, then float32 mean[63], std[63], w0[63], w1[63], bias[2]. */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    int32_t d = *(int32_t*)(wb + 4);
    int32_t H = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (magic != 0x4449464C || d != 63 || H != 0 || C != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * d * 4 + 4L * C; /* mean,std,w0,w1,bias */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float*)(wb + 16);
    const float *std = mean + d;
    const float *w0 = std + d;
    const float *w1 = w0 + d;
    const float *bias = w1 + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float s0 = bias[0], s1 = bias[1];
        for (int j = 0; j < 63; j++) {
            int16_t diff = (int16_t)xi[j + 1] - (int16_t)xi[j];
            float z = (diff - mean[j]) / std[j];
            s0 += z * w0[j];
            s1 += z * w1[j];
        }
        unsigned char best = (s1 > s0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```