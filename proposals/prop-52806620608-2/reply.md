```hypothesis
The anomaly windows are 64-sample noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. A linear model on raw bytes (label-linear) ignores temporal structure. A 64-point DFT concentrates normal sinusoid energy into a single bin, while anomalies spread energy (spike), add DC (level shift), or move the peak (frequency change). A linear classifier on the 33 DFT magnitudes (label-dftlin) should detect these with far fewer parameters and lower CPU cost than an MLP, while beating label-linear accuracy.
```

```python
"""label-dftlin: DFT-magnitude linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4446544C ('DFTL'), int32 num_features (33),
float32 weights[33*2], float32 bias[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DFT_FEATS = 33  # rfft of 64 real samples -> 33 complex bins


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Convert bytes to float: (b/255)*8 - 4
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Compute DFT magnitudes (rfft)
    X_fft = np.fft.rfft(X_float, n=64)  # shape (n, 33)
    X_feat = np.abs(X_fft).astype(np.float32)  # magnitudes
    k = X_feat.shape[1]
    assert k == DFT_FEATS

    rng = np.random.default_rng(SEED)
    # Linear model: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_feat[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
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

    # Pack weights: magic, num_features, W (k*C), b (C)
    magic = 0x4446544C  # 'DFTL'
    out = struct.pack("<2i", magic, k)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dftlin inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x4446544C, int32 K (=33), float32 W[K*2], float32 b[2]. */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x4446544C) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hdr[1];
    if (K != 33) { fprintf(stderr, "unexpected K=%d\n", K); return 3; }
    int C = 2;
    long expected = 8 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(wb + 8);
    const float *b = (const float *)(wb + 8 + (long)K * C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DFT cos/sin tables for k=0..32, n=0..63 */
    static float cos_table[33][64];
    static float sin_table[33][64];
    static int tables_ready = 0;
    if (!tables_ready) {
        for (int k = 0; k < 33; k++) {
            for (int n = 0; n < 64; n++) {
                float angle = -2.0f * M_PI * k * n / 64.0f;
                cos_table[k][n] = cosf(angle);
                sin_table[k][n] = sinf(angle);
            }
        }
        tables_ready = 1;
    }

    float features[33];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert bytes to float: (b/255)*8 - 4 */
        float samples[64];
        for (int n = 0; n < 64; n++) {
            samples[n] = (xi[n] / 255.0f) * 8.0f - 4.0f;
        }

        /* Compute DFT magnitudes for k=0..32 */
        for (int kk = 0; kk < 33; kk++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                re += samples[n] * cos_table[kk][n];
                im += samples[n] * sin_table[kk][n];  // sin_table already has -sin(angle)
            }
            features[kk] = sqrtf(re*re + im*im);
        }

        /* Linear classification */
        scores[0] = b[0]; scores[1] = b[1];
        for (int kk = 0; kk < 33; kk++) {
            scores[0] += features[kk] * W[kk * 2 + 0];
            scores[1] += features[kk] * W[kk * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```