```hypothesis
The anomaly task injects three distinct temporal patterns (spike, level shift, frequency change) into noisy sinusoids. A per-position linear model (label-linear) cannot efficiently capture these global properties. A compact set of 12 handcrafted statistical features (mean, variance, max diff, autocorrelation, etc.) directly targets each anomaly type. A tiny MLP (12→16→2) on these features should exceed label-linear accuracy with far fewer parameters and lower inference cost. If dev accuracy does not beat label-linear, the feature set is insufficient for the frequency-change anomaly.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
MAGIC = 0x53544154  # "STAT"
NUM_FEAT = 12
NUM_CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(buf):
    """buf: bytes length 64 -> float32[12]"""
    x = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    x = x * (8.0/255.0) - 4.0          # dequantize
    mean = x.mean()
    std = x.std()
    feats = np.empty(NUM_FEAT, dtype=np.float32)
    feats[0] = mean
    feats[1] = std
    feats[2] = x.max()
    feats[3] = x.min()
    diff1 = x[1:] - x[:-1]
    feats[4] = np.abs(diff1).max()
    diff2 = diff1[1:] - diff1[:-1]
    feats[5] = np.abs(diff2).max()
    half = 32
    feats[6] = x[:half].mean() - x[half:].mean()
    xc = x - mean
    denom = np.sum(xc*xc)
    feats[7] = np.sum(xc[1:]*xc[:-1]) / denom if denom > 0 else 0.0
    feats[8] = np.sum((xc[1:] * xc[:-1]) < 0) / 63.0
    feats[9] = np.sum(diff1*diff1)
    m3 = np.mean(xc**3)
    feats[10] = m3 / (std**3) if std > 0 else 0.0
    m4 = np.mean(xc**4)
    feats[11] = m4 / (std**4) - 3.0 if std > 0 else 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    y = np.array([b[0] for b in y_bytes], dtype=np.int64)
    n = len(X_bytes)
    # compute features
    X_feat = np.zeros((n, NUM_FEAT), dtype=np.float32)
    for i, buf in enumerate(X_bytes):
        X_feat[i] = compute_features(buf)
    # normalize
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-8
    X_norm = (X_feat - feat_mean) / feat_std
    # init MLP
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NUM_FEAT, HIDDEN)) * math.sqrt(6.0 / NUM_FEAT)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, NUM_CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X_norm[idx], y[idx]
            # forward
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = probs / len(yy)  # gradient wrt logits
            # backprop
            g_W2 = h_relu.T @ g + L2 * W2
            g_b2 = g.sum(axis=0)
            g_h = g @ W2.T
            g_h[h <= 0] = 0.0
            g_W1 = x.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    out = struct.pack("<4i", MAGIC, NUM_FEAT, HIDDEN, NUM_CLASSES)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void compute_features(const unsigned char *buf, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = buf[i] * (8.0f/255.0f) - 4.0f;
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float std = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; std += d*d; }
    std = sqrtf(std / 64.0f);
    float maxv = x[0], minv = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] > maxv) maxv = x[i]; if (x[i] < minv) minv = x[i]; }
    feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
    float diff1[63];
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) { diff1[i] = x[i+1] - x[i]; float ad = fabsf(diff1[i]); if (ad > max_abs_diff1) max_abs_diff1 = ad; }
    feat[4] = max_abs_diff1;
    float diff2[62];
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) { diff2[i] = diff1[i+1] - diff1[i]; float ad = fabsf(diff2[i]); if (ad > max_abs_diff2) max_abs_diff2 = ad; }
    feat[5] = max_abs_diff2;
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    feat[6] = mean_first/32.0f - mean_second/32.0f;
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    float denom = 0.0f, num = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i]*xc[i];
    for (int i = 1; i < 64; i++) num += xc[i]*xc[i-1];
    feat[7] = (denom > 0.0f) ? num / denom : 0.0f;
    int zc = 0;
    for (int i = 1; i < 64; i++) if (xc[i]*xc[i-1] < 0.0f) zc++;
    feat[8] = zc / 63.0f;
    float sum_sq_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_sq_diff1 += diff1[i]*diff1[i];
    feat[9] = sum_sq_diff1;
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xc[i]; m3 += d*d*d; m4 += d*d*d*d; }
    m3 /= 64.0f; m4 /= 64.0f;
    feat[10] = (std > 0.0f) ? m3 / (std*std*std) : 0.0f;
    feat[11] = (std > 0.0f) ? m4 / (std*std*std*std) - 3.0f : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t*)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int num_feat = hdr[1], hidden = hdr[2], num_classes = hdr[3];
    if (num_feat != 12 || hidden != 16 || num_classes != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4*(num_feat*2 + num_feat*hidden + hidden + hidden*num_classes + num_classes);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float*)(hdr + 4);
    float *feat_mean = p; p += num_feat;
    float *feat_std  = p; p += num_feat;
    float *W1 = p; p += num_feat * hidden;
    float *b1 = p; p += hidden;
    float *W2 = p; p += hidden * num_classes;
    float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], norm[12], h[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 12; j++) norm[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int j = 0; j < 12; j++) sum += norm[j] * W1[j*hidden + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < num_classes; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) sum += h[u] * W2[u*num_classes + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```