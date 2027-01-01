```hypothesis
Family: label-anomfeat (anomaly-specific feature MLP).  
Why: The data are 64-sample quantized noisy sinusoids with three anomaly types (spike, level shift, frequency change). Hand-crafted features (mean, std, first/second differences, autocorrelations, spike counts, zero-crossings, peak spacing) capture these anomalies directly. A tiny MLP (14→16→2) on top is fast and expressive.  
Failure signal: dev accuracy ≤ 0.9785 (current featmlp) or instructions/item > 10k.
```

```python
"""label-anomfeat: anomaly-specific feature MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100
HIDDEN = 16
N_FEAT = 14
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-6
    f[:, 0] = mean
    f[:, 1] = std
    # first differences
    d1 = x[:, 1:] - x[:, :-1]
    f[:, 2] = d1.max(axis=1)
    f[:, 3] = d1.min(axis=1)
    # second differences
    d2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]
    f[:, 4] = d2.max(axis=1)
    f[:, 5] = d2.min(axis=1)
    # autocorrelations lag 1..4
    xc = x - mean[:, None]
    var = (xc * xc).sum(axis=1)
    for lag in range(1, 5):
        cov = (xc[:, lag:] * xc[:, :-lag]).sum(axis=1)
        f[:, 5 + lag] = cov / (var + 1e-6)
    # spike counts (> mean + 3*std, < mean - 3*std)
    hi = mean + 3 * std
    lo = mean - 3 * std
    f[:, 10] = (x > hi[:, None]).sum(axis=1)
    f[:, 11] = (x < lo[:, None]).sum(axis=1)
    # zero-crossing rate of centered signal
    s = np.sign(xc)
    zc = (s[:, 1:] * s[:, :-1] < 0).sum(axis=1)
    f[:, 12] = zc / 63.0
    # average peak distance (period estimate)
    peak_dist = np.full(n, 64.0, dtype=np.float32)
    for i in range(n):
        d = xc[i]
        peaks = np.where((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:]))[0] + 1
        if len(peaks) >= 2:
            peak_dist[i] = np.diff(peaks).mean()
    f[:, 13] = peak_dist
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # features
    F = extract_features(X)
    # normalize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-6
    Z = ((F - f_mean) / f_std).astype(np.float32)
    n, k = Z.shape
    # init MLP
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, HIDDEN, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], hidden = hd[2], C = hd[3];
    if (n_feat != 14 || hidden != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * hidden + hidden + hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += n_feat;
    const float *f_std = p; p += n_feat;
    const float *W1 = p; p += n_feat * hidden;
    const float *b1 = p; p += hidden;
    const float *W2 = p; p += hidden * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], hidden_act[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        // mean, std
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f) + 1e-6f;
        // first differences
        float d1_max = -1e9f, d1_min = 1e9f;
        for (int j = 1; j < 64; j++) {
            float d = xf[j] - xf[j-1];
            if (d > d1_max) d1_max = d;
            if (d < d1_min) d1_min = d;
        }
        // second differences
        float d2_max = -1e9f, d2_min = 1e9f;
        for (int j = 2; j < 64; j++) {
            float d = xf[j] - 2.0f*xf[j-1] + xf[j-2];
            if (d > d2_max) d2_max = d;
            if (d < d2_min) d2_min = d;
        }
        // autocorrelations lag 1..4
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float var_sum = 0.0f;
        for (int j = 0; j < 64; j++) var_sum += xc[j] * xc[j];
        float ac[4];
        for (int lag = 1; lag <= 4; lag++) {
            float cov = 0.0f;
            for (int j = lag; j < 64; j++) cov += xc[j] * xc[j-lag];
            ac[lag-1] = cov / (var_sum + 1e-6f);
        }
        // spike counts
        float hi = mean + 3.0f * std;
        float lo = mean - 3.0f * std;
        int cnt_hi = 0, cnt_lo = 0;
        for (int j = 0; j < 64; j++) {
            if (xf[j] > hi) cnt_hi++;
            if (xf[j] < lo) cnt_lo++;
        }
        // zero-crossing rate
        int zc = 0;
        for (int j = 1; j < 64; j++) if (xc[j] * xc[j-1] < 0.0f) zc++;
        float zcr = zc / 63.0f;
        // peak distance
        int peaks[64], n_peaks = 0;
        for (int j = 1; j < 63; j++) if (xc[j] > xc[j-1] && xc[j] > xc[j+1]) peaks[n_peaks++] = j;
        float peak_dist = 64.0f;
        if (n_peaks >= 2) {
            float sum = 0.0f;
            for (int j = 1; j < n_peaks; j++) sum += peaks[j] - peaks[j-1];
            peak_dist = sum / (n_peaks - 1);
        }
        // pack features
        float raw_feat[14] = {mean, std, d1_max, d1_min, d2_max, d2_min,
                              ac[0], ac[1], ac[2], ac[3],
                              (float)cnt_hi, (float)cnt_lo, zcr, peak_dist};
        for (int j = 0; j < 14; j++) feat[j] = (raw_feat[j] - f_mean[j]) / f_std[j];
        // hidden layer
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int j = 0; j < 14; j++) sum += feat[j] * W1[j * hidden + h];
            hidden_act[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++) sum += hidden_act[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```