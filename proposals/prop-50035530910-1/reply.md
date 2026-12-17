```hypothesis
Family: label-anomfeat (anomaly feature linear).
Why: The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted temporal features (statistics, differences, autocorrelation, DFT magnitudes) capture these patterns better than raw bytes. A linear model on 16 features has far fewer parameters (32 vs 32k) and lower inference cost.
Failure: Dev accuracy ≤ label-linear, or feature computation overhead makes it slower per item.
```

```python
"""label-anomfeat: hand-crafted temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x414E4F4D  # 'ANOM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(bytes_64: np.ndarray) -> np.ndarray:
    """bytes_64: uint8[64] -> float32[16]"""
    x = (bytes_64.astype(np.float32) / 255.0) * 8.0 - 4.0  # dequantize
    f = np.empty(N_FEAT, dtype=np.float32)
    # 0: mean
    f[0] = x.mean()
    # 1: std
    f[1] = x.std()
    # 2: min
    f[2] = x.min()
    # 3: max
    f[3] = x.max()
    # first differences
    d1 = np.diff(x)
    # 4: mean abs first diff
    f[4] = np.abs(d1).mean()
    # 5: max abs first diff
    f[5] = np.abs(d1).max()
    # second differences
    d2 = np.diff(d1)
    # 6: mean abs second diff
    f[6] = np.abs(d2).mean()
    # 7: autocorr lag 1
    if x.std() > 1e-8:
        f[7] = np.corrcoef(x[:-1], x[1:])[0, 1]
    else:
        f[7] = 0.0
    # 8: autocorr lag 2
    if x.std() > 1e-8:
        f[8] = np.corrcoef(x[:-2], x[2:])[0, 1]
    else:
        f[8] = 0.0
    # 9: zero crossing rate
    f[9] = ((x[:-1] * x[1:]) < 0).sum() / 63.0
    # 10-15: DFT magnitudes at k=1..6
    N = 64
    for k in range(1, 7):
        cos = np.cos(2 * np.pi * k * np.arange(N) / N)
        sin = np.sin(2 * np.pi * k * np.arange(N) / N)
        re = np.dot(x, cos)
        im = np.dot(x, sin)
        f[9 + k] = math.sqrt(re * re + im * im)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features for all windows
    Z = np.empty((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        Z[i] = compute_features(X_bytes[i])

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: W[N_FEAT, C], b[C]
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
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
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin: magic, n_feat, H, C, W (row-major), b
    out = struct.pack("<4i", MAGIC, N_FEAT, 0, C)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

/* Compute 16 features from 64 bytes (same as train.py). */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0, sum2 = 0;
    float minv = x[0], maxv = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        sum2 += x[i] * x[i];
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = variance > 0 ? sqrtf(variance) : 0.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;

    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    float mean_abs_d1 = 0, max_abs_d1 = 0;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(d1[i]);
        mean_abs_d1 += ad;
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    feat[4] = mean_abs_d1 / 63.0f;
    feat[5] = max_abs_d1;

    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mean_abs_d2 = 0;
    for (int i = 0; i < 62; i++) mean_abs_d2 += fabsf(d2[i]);
    feat[6] = mean_abs_d2 / 62.0f;

    /* autocorr lag 1 and 2 */
    float ac1 = 0, ac2 = 0;
    if (std > 1e-8f) {
        for (int i = 0; i < 63; i++) ac1 += (x[i] - mean) * (x[i+1] - mean);
        for (int i = 0; i < 62; i++) ac2 += (x[i] - mean) * (x[i+2] - mean);
        ac1 /= (63 * variance);
        ac2 /= (62 * variance);
    }
    feat[7] = ac1;
    feat[8] = ac2;

    /* zero crossing rate */
    int zc = 0;
    for (int i = 0; i < 63; i++) if (x[i] * x[i+1] < 0) zc++;
    feat[9] = zc / 63.0f;

    /* DFT magnitudes k=1..6 */
    for (int k = 1; k <= 6; k++) {
        float re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            float angle = 2 * M_PI * k * i / 64.0f;
            re += x[i] * cosf(angle);
            im += x[i] * sinf(angle);
        }
        feat[9 + k] = sqrtf(re*re + im*im);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || H != 0 || C != 2) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * (n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < n_feat; j++) s += feat[j] * W[j * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```