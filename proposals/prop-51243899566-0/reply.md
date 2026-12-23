```hypothesis
Family: label-tsfeat-linear (time-series feature linear).  
Why: The anomaly types (spike, level shift, frequency change) are classic time-series patterns that are poorly captured by per-byte independent z-scoring. A small set of hand-crafted temporal features (mean, std, differences, zero-crossings, autocorrelation, half-window statistics) directly targets these anomalies. A linear classifier on these features should exceed raw-byte logistic regression at similar or lower inference cost (10 features vs 64 bytes).  
Failure signal: If dev accuracy does not beat label-linear by ≥1% absolute, the features are insufficient and a learned temporal model (e.g., tiny 1D CNN) would be needed.
```

```python
"""label-tsfeat-linear: time-series feature extractor + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (10): mean, std, range, mean|diff1|, max|diff1|, mean|diff2|,
zero-crossings, autocorr(1), diff1 energy, half-window mean diff.
Dequantize bytes to original float range [-4,4] via x = (b/255)*8 - 4.
Train: Adam on softmax (2 classes), same hyperparams as label-linear.
Weights format: magic 0x5453464C, int32 F, int32 C, float32 mean[F], std[F], W[C][F], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
F = 10              # number of features
C = 2               # classes (fixed by task)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    """Convert uint8 array (0..255) to float32 in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32."""
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64)
    feats = np.zeros((n, F), dtype=np.float32)

    # 1: mean
    feats[:, 0] = X.mean(axis=1)
    # 2: std
    feats[:, 1] = X.std(axis=1)
    # 3: range
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)

    diff1 = X[:, 1:] - X[:, :-1]           # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 4: mean |diff1|
    feats[:, 3] = abs_diff1.mean(axis=1)
    # 5: max |diff1|
    feats[:, 4] = abs_diff1.max(axis=1)

    diff2 = X[:, 2:] - 2*X[:, 1:-1] + X[:, :-2]  # (n, 62)
    # 6: mean |diff2|
    feats[:, 5] = np.abs(diff2).mean(axis=1)

    # 7: zero crossings of (X - mean)
    Xc = X - X.mean(axis=1, keepdims=True)
    signs = np.sign(Xc)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 6] = zero_cross.astype(np.float32)

    # 8: autocorrelation at lag 1
    num = (Xc[:, 1:] * Xc[:, :-1]).sum(axis=1)
    den = (Xc * Xc).sum(axis=1) + 1e-8
    feats[:, 7] = num / den

    # 9: diff1 energy (sum of squares)
    feats[:, 8] = (diff1 * diff1).sum(axis=1)

    # 10: half-window mean difference (first 32 vs last 32)
    half = X.shape[1] // 2
    feats[:, 9] = X[:, :half].mean(axis=1) - X[:, half:].mean(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = extract_features(X_bytes)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    # Linear classifier: W (F, C), b (C)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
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

    # Save weights
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()   # (F, C) row-major -> C rows of F in memory? We'll write row-major (F*C)
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat-linear inference: ./infer weights.bin in.rec N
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

/* Compute the 10 features from 64 uint8 bytes (dequantized to [-4,4]). */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }

    // 1: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feat[0] = mean;

    // 2: std, 3: range
    float var = 0.0f, minv = x[0], maxv = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    feat[1] = sqrtf(var / 64.0f);
    feat[2] = maxv - minv;

    // diff1 and diff2
    float diff1[63], abs_diff1[63];
    float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff1[i] = x[i+1] - x[i];
        abs_diff1[i] = fabsf(diff1[i]);
        sum_abs_diff1 += abs_diff1[i];
        if (abs_diff1[i] > max_abs_diff1) max_abs_diff1 = abs_diff1[i];
    }
    feat[3] = sum_abs_diff1 / 63.0f;
    feat[4] = max_abs_diff1;

    // diff2
    float sum_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = x[i+2] - 2.0f*x[i+1] + x[i];
        sum_abs_diff2 += fabsf(d2);
    }
    feat[5] = sum_abs_diff2 / 62.0f;

    // 7: zero crossings of (x - mean)
    int zero_cross = 0;
    float prev_sign = (x[0] - mean) >= 0 ? 1.0f : -1.0f;
    for (int i = 1; i < 64; i++) {
        float cur_sign = (x[i] - mean) >= 0 ? 1.0f : -1.0f;
        if (cur_sign * prev_sign < 0) zero_cross++;
        prev_sign = cur_sign;
    }
    feat[6] = (float)zero_cross;

    // 8: autocorr lag 1
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 64; i++) {
        float xc = x[i] - mean;
        den += xc * xc;
        if (i < 63) num += xc * (x[i+1] - mean);
    }
    feat[7] = (den > 1e-8f) ? num / den : 0.0f;

    // 9: diff1 energy
    float energy = 0.0f;
    for (int i = 0; i < 63; i++) energy += diff1[i] * diff1[i];
    feat[8] = energy;

    // 10: half-window mean diff
    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    feat[9] = sum_first / 32.0f - sum_second / 32.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wbuf;
    if (hdr[0] != 0x5453464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L*F + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hdr + 3);
    const float *sd = mu + F;
    const float *W  = sd + F;          // row-major F x C
    const float *b  = W  + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], z[10], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        // standardize
        for (int j = 0; j < F; j++) z[j] = (feat[j] - mu[j]) / sd[j];

        // logits = z @ W + b
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += z[j] * W[j * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```