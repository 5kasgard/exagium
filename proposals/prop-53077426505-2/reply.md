```hypothesis
The family "tsfeat" computes 16 handcrafted time-series features (mean, std, min, max, max/mean absolute first/second differences, zero-crossings, lag-1 autocorrelation, high-frequency energy, half-window mean ratio, median absolute deviation, skewness, kurtosis, peak-to-peak, outlier count) from each 64-byte window. Features are z-scored per training set and fed to a small MLP (one hidden layer of 16 ReLU units) trained with Adam. This directly targets the three anomaly types (spike, level shift, frequency change) with O(64) ops per window, beating label-linear's per-position ordinal features. Failure: dev accuracy ≤0.97 or inference >10k instructions/item.
```
```python
"""tsfeat: handcrafted time-series features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x54534654, int32 F, H, C; float32 mean[F], std[F];
if H>0: W1[F,H], b1[H], W2[H,C], b2[C] else: W1[F,C], b1[C]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16  # hidden units; 0 for linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 16), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    feats[:,0] = x.mean(axis=1)
    # 1: std
    feats[:,1] = x.std(axis=1)
    # 2: min
    feats[:,2] = x.min(axis=1)
    # 3: max
    feats[:,3] = x.max(axis=1)
    # 4: max absolute first difference
    diff1 = np.abs(np.diff(x, axis=1))
    feats[:,4] = diff1.max(axis=1)
    # 5: mean absolute first difference
    feats[:,5] = diff1.mean(axis=1)
    # 6: max absolute second difference
    diff2 = np.abs(np.diff(x, n=2, axis=1))
    feats[:,6] = diff2.max(axis=1)
    # 7: zero crossings of (x - mean)
    xc = x - x.mean(axis=1, keepdims=True)
    signs = np.sign(xc)
    zc = ((signs[:,:-1] * signs[:,1:]) < 0).sum(axis=1)
    feats[:,7] = zc
    # 8: lag-1 autocorrelation
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:,:-1] * xm[:,1:]).sum(axis=1)
    den = (xm**2).sum(axis=1) + 1e-12
    feats[:,8] = num / den
    # 9: high-frequency energy (sum of squared first differences)
    feats[:,9] = (diff1**2).sum(axis=1)
    # 10: ratio of mean first half / second half (avoid div by zero)
    half = x.shape[1] // 2
    mean1 = x[:,:half].mean(axis=1)
    mean2 = x[:,half:].mean(axis=1)
    feats[:,10] = mean1 / (mean2 + 1e-12)
    # 11: median absolute deviation from median
    med = np.median(x, axis=1)
    mad = np.median(np.abs(x - med[:,None]), axis=1)
    feats[:,11] = mad
    # 12: skewness
    std = feats[:,1] + 1e-12
    feats[:,12] = ((x - feats[:,0][:,None])**3).mean(axis=1) / (std**3)
    # 13: kurtosis
    feats[:,13] = ((x - feats[:,0][:,None])**4).mean(axis=1) / (std**4) - 3.0
    # 14: peak-to-peak
    feats[:,14] = feats[:,3] - feats[:,2]
    # 15: outlier count (> mean + 2*std)
    threshold = feats[:,0] + 2 * feats[:,1]
    feats[:,15] = (x > threshold[:,None]).sum(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 16
    H = HIDDEN

    # Compute features
    Z = compute_features(X_bytes)  # (n, F) float64
    # Normalize
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    Z = Z.astype(np.float32)
    n, _ = Z.shape

    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W1 + b1
            # softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            if H:
                grad_W2 = h.T @ g + L2 * W2
                grad_b2 = g.sum(0)
                gh = g @ W2.T
                gh[a <= 0] = 0.0  # ReLU mask
                grad_W1 = z.T @ gh + L2 * W1
                grad_b1 = gh.sum(0)
                grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = z.T @ g + L2 * W1
                grad_b1 = g.sum(0)
                grads = [grad_W1, grad_b1]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x54534654, F, H, C)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    if H:
        out += params[0].astype(np.float32).tobytes()
        out += params[1].astype(np.float32).tobytes()
        out += params[2].astype(np.float32).tobytes()
        out += params[3].astype(np.float32).tobytes()
    else:
        out += params[0].astype(np.float32).tobytes()
        out += params[1].astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* tsfeat inference: ./infer weights.bin in.rec N
 * Reads weights (magic 0x54534654, F, H, C), computes 16 features per 64-byte window,
 * normalizes, runs MLP (or linear), outputs class byte (0/1). */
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

static void compute_features(const unsigned char *x, float *feat) {
    // x: 64 bytes
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = variance > 0 ? sqrtf(variance) : 1.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;

    // first differences
    float max_diff1 = 0.0f, sum_diff1 = 0.0f;
    float prev = (float)x[0];
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i];
        float d = fabsf(cur - prev);
        if (d > max_diff1) max_diff1 = d;
        sum_diff1 += d;
        prev = cur;
    }
    feat[4] = max_diff1;
    feat[5] = sum_diff1 / 63.0f;

    // second differences
    float max_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = fabsf((float)x[i] - 2.0f * (float)x[i-1] + (float)x[i-2]);
        if (d > max_diff2) max_diff2 = d;
    }
    feat[6] = max_diff2;

    // zero crossings of (x - mean)
    int zc = 0;
    float prev_sign = (x[0] > mean) ? 1.0f : -1.0f;
    for (int i = 1; i < 64; i++) {
        float cur_sign = (x[i] > mean) ? 1.0f : -1.0f;
        if (prev_sign * cur_sign < 0) zc++;
        prev_sign = cur_sign;
    }
    feat[7] = (float)zc;

    // lag-1 autocorrelation
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) {
        float a = (float)x[i] - mean;
        float b = (float)x[i+1] - mean;
        num += a * b;
        den += a * a;
    }
    den += ((float)x[63] - mean) * ((float)x[63] - mean);
    feat[8] = (den > 0) ? num / den : 0.0f;

    // high-frequency energy (sum of squared first differences)
    float hf_energy = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = (float)x[i] - (float)x[i-1];
        hf_energy += d * d;
    }
    feat[9] = hf_energy;

    // half-window mean ratio
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += (float)x[i];
    for (int i = 32; i < 64; i++) sum2 += (float)x[i];
    feat[10] = sum1 / (sum2 + 1e-12f);

    // median absolute deviation from median
    // simple median via sorting 64 elements (small, use insertion sort)
    float sorted[64];
    for (int i = 0; i < 64; i++) sorted[i] = (float)x[i];
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    float median = (sorted[31] + sorted[32]) * 0.5f;
    float mad_sum = 0.0f;
    for (int i = 0; i < 64; i++) mad_sum += fabsf((float)x[i] - median);
    feat[11] = mad_sum / 64.0f;

    // skewness and kurtosis
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = (float)x[i] - mean;
        float d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= 64.0f; m4 /= 64.0f;
    float std3 = std * std * std;
    float std4 = std3 * std;
    feat[12] = (std3 > 0) ? m3 / std3 : 0.0f;
    feat[13] = (std4 > 0) ? m4 / std4 - 3.0f : -3.0f;

    // peak-to-peak
    feat[14] = maxv - minv;

    // outlier count (> mean + 2*std)
    float threshold = mean + 2.0f * std;
    int outliers = 0;
    for (int i = 0; i < 64; i++) if ((float)x[i] > threshold) outliers++;
    feat[15] = (float)outliers;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || C != 2 || H < 0 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: 16 + 4*(F + F) + 4*(F*H + H + H*C + C) if H else 4*(F*C + C)
    long expected = 16 + 4L * (2L * F) + (H ? 4L * ((long)F * H + H + (long)H * C + C) : 4L * ((long)F * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W1 = std + F;
    const float *b1 = W1 + (long)F * (H ? H : C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mean[j]) / std[j];
        // forward
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
                hidden[h] = sum > 0 ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * C + c];
                logits[c] = sum;
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```