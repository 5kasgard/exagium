```hypothesis
Family: anomstat (anomaly statistics). Extracts 16 handcrafted time-series features targeting the three anomaly types (spike, level shift, frequency change), then uses a tiny 2-class linear model. Features: global/local mean/std, max |diff|/|diff2|, zero-crossing rates per half, range, median absolute deviation. Why: The anomalies have distinct statistical signatures; a linear model on these features is highly expressive for this task, deterministic, and extremely fast at inference (≈3000 ops/item). Failure mode: If the sinusoid frequency varies widely across windows, half-window statistics may not cleanly separate frequency-change anomalies from normal variation.
```

```python
"""anomstat family: handcrafted statistical features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 16), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: global mean
    feats[:, 0] = x.mean(axis=1)
    # 1: global std
    feats[:, 1] = x.std(axis=1)
    # 2: mean first half
    feats[:, 2] = x[:, :32].mean(axis=1)
    # 3: mean second half
    feats[:, 3] = x[:, 32:].mean(axis=1)
    # 4: std first half
    feats[:, 4] = x[:, :32].std(axis=1)
    # 5: std second half
    feats[:, 5] = x[:, 32:].std(axis=1)
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 6: max |diff|
    feats[:, 6] = np.abs(diff).max(axis=1)
    # 7: mean |diff|
    feats[:, 7] = np.abs(diff).mean(axis=1)
    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    # 8: max |diff2|
    feats[:, 8] = np.abs(diff2).max(axis=1)
    # 9: mean |diff2|
    feats[:, 9] = np.abs(diff2).mean(axis=1)
    # zero crossing rate: sign changes in (x - global_mean)
    xm = x - x.mean(axis=1, keepdims=True)
    # first half zero crossings (indices 0..31 -> 30 intervals)
    sign1 = np.sign(xm[:, :31]) * np.sign(xm[:, 1:32])
    feats[:, 10] = (sign1 < 0).sum(axis=1).astype(np.float32) / 30.0
    # second half zero crossings (indices 32..63 -> 30 intervals)
    sign2 = np.sign(xm[:, 32:63]) * np.sign(xm[:, 33:64])
    feats[:, 11] = (sign2 < 0).sum(axis=1).astype(np.float32) / 30.0
    # 12: max value
    feats[:, 12] = x.max(axis=1)
    # 13: min value
    feats[:, 13] = x.min(axis=1)
    # 14: range
    feats[:, 14] = feats[:, 12] - feats[:, 13]
    # 15: mean absolute deviation from median
    med = np.median(x, axis=1)
    feats[:, 15] = np.abs(x - med[:, None]).mean(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64, "anomstat expects 64-byte input"
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # Extract features
    feats = extract_features(X)  # (n, 16)
    # Standardize features on training data
    f_mean = feats.mean(axis=0).astype(np.float32)
    f_std = feats.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((feats - f_mean) / f_std).astype(np.float32)  # (n, 16)
    k = Z.shape[1]
    # Initialize weights: W[C, k], b[C]
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (C, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            scores = z @ W.T + b  # (batch, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)  # (batch, C)
            # Gradients
            grad_W = grad.T @ z + L2 * W  # (C, k)
            grad_b = grad.sum(axis=0)     # (C,)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights: magic, F, C, f_mean[F], f_std[F], W[C*F], b[C]
    magic = 0x414E4F53  # 'ANOS'
    out = struct.pack("<3i", magic, k, C)
    out += f_mean.tobytes()
    out += f_std.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomstat family: statistical features + linear classifier.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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

// Compute features for one 64-byte window
static void compute_features(const unsigned char *x, float *feat) {
    // Convert to float
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // 0: global mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    feat[0] = sum / 64.0f;

    // 1: global std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - feat[0]; var += d * d; }
    feat[1] = sqrtf(var / 64.0f);

    // 2: mean first half
    sum = 0.0f;
    for (int i = 0; i < 32; i++) sum += xf[i];
    feat[2] = sum / 32.0f;

    // 3: mean second half
    sum = 0.0f;
    for (int i = 32; i < 64; i++) sum += xf[i];
    feat[3] = sum / 32.0f;

    // 4: std first half
    var = 0.0f;
    for (int i = 0; i < 32; i++) { float d = xf[i] - feat[2]; var += d * d; }
    feat[4] = sqrtf(var / 32.0f);

    // 5: std second half
    var = 0.0f;
    for (int i = 32; i < 64; i++) { float d = xf[i] - feat[3]; var += d * d; }
    feat[5] = sqrtf(var / 32.0f);

    // First differences
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = xf[i+1] - xf[i];

    // 6: max |diff|
    float max_abs = 0.0f;
    for (int i = 0; i < 63; i++) { float a = fabsf(diff[i]); if (a > max_abs) max_abs = a; }
    feat[6] = max_abs;

    // 7: mean |diff|
    sum = 0.0f;
    for (int i = 0; i < 63; i++) sum += fabsf(diff[i]);
    feat[7] = sum / 63.0f;

    // Second differences
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];

    // 8: max |diff2|
    max_abs = 0.0f;
    for (int i = 0; i < 62; i++) { float a = fabsf(diff2[i]); if (a > max_abs) max_abs = a; }
    feat[8] = max_abs;

    // 9: mean |diff2|
    sum = 0.0f;
    for (int i = 0; i < 62; i++) sum += fabsf(diff2[i]);
    feat[9] = sum / 62.0f;

    // Zero crossing rate: sign changes in (x - global_mean)
    // First half: indices 0..31, 30 intervals
    int zc1 = 0;
    for (int i = 0; i < 30; i++) {
        float d1 = xf[i] - feat[0];
        float d2 = xf[i+1] - feat[0];
        if (d1 * d2 < 0.0f) zc1++;
    }
    feat[10] = (float)zc1 / 30.0f;

    // Second half: indices 32..63, 30 intervals
    int zc2 = 0;
    for (int i = 32; i < 62; i++) {
        float d1 = xf[i] - feat[0];
        float d2 = xf[i+1] - feat[0];
        if (d1 * d2 < 0.0f) zc2++;
    }
    feat[11] = (float)zc2 / 30.0f;

    // 12: max value
    float maxv = xf[0];
    for (int i = 1; i < 64; i++) if (xf[i] > maxv) maxv = xf[i];
    feat[12] = maxv;

    // 13: min value
    float minv = xf[0];
    for (int i = 1; i < 64; i++) if (xf[i] < minv) minv = xf[i];
    feat[13] = minv;

    // 14: range
    feat[14] = maxv - minv;

    // 15: mean absolute deviation from median
    float sorted[64];
    memcpy(sorted, xf, 64 * sizeof(float));
    // Insertion sort
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    float med = (sorted[31] + sorted[32]) * 0.5f;
    sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += fabsf(xf[i] - med);
    feat[15] = sum / 64.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x414E4F53) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * F * 2 + 4L * C * F + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *f_mean = (float *)(wb + 12);
    float *f_std = f_mean + F;
    float *W = f_std + F;  // [C][F] row-major
    float *b = W + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        // Standardize and compute scores
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) {
                float z = (feat[j] - f_mean[j]) / f_std[j];
                s += z * W[c * F + j];
            }
            scores[c] = s;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```