```hypothesis
Family: label-featmlp (statistical features + small MLP).
Why: Anomalies (spike, level shift, frequency change) produce distinct statistical signatures — large jumps in differences, mean shifts, altered autocorrelation — that per-position linear models capture poorly. A compact set of hand-crafted features summarizes these signatures, and a tiny MLP (16 hidden units) learns non-linear boundaries. Inference computes ~10 features + one ReLU layer, staying fast.
Failure: If dev accuracy does not exceed label-linear by ≥0.5% absolute, the feature set is insufficient.
```

```python
"""label-featmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic 0x464D4C31, n_feat, n_hidden, n_class
  float32 feat_mean[n_feat], feat_std[n_feat]
  float32 W1[n_feat][n_hidden], b1[n_hidden]
  float32 W2[n_hidden][n_class], b2[n_class]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_HIDDEN = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, n_feat) float32"""
    n = X_bytes.shape[0]
    x = X_bytes.astype(np.float32)
    feats = []
    # 1. mean
    feats.append(x.mean(axis=1, keepdims=True))
    # 2. std
    feats.append(x.std(axis=1, keepdims=True))
    # 3. min
    feats.append(x.min(axis=1, keepdims=True))
    # 4. max
    feats.append(x.max(axis=1, keepdims=True))
    # first differences
    diff = x[:, 1:] - x[:, :-1]          # (n, 63)
    abs_diff = np.abs(diff)
    # 5. max absolute first difference
    feats.append(abs_diff.max(axis=1, keepdims=True))
    # 6. mean absolute first difference
    feats.append(abs_diff.mean(axis=1, keepdims=True))
    # 7. zero-crossing count of (x - mean)
    xc = x - x.mean(axis=1, keepdims=True)
    signs = np.sign(xc)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1, keepdims=True)
    feats.append(zc.astype(np.float32))
    # 8. autocorrelation lag 1
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1, keepdims=True)
    den = (xc * xc).sum(axis=1, keepdims=True) + 1e-8
    feats.append(num / den)
    # 9. autocorrelation lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1, keepdims=True)
    feats.append(num2 / den)
    # 10. dominant frequency index (via DFT magnitude max over first 8 bins)
    # Use simple DFT for 64 points, but we only need first 8 bins (0..7)
    # Compute real DFT magnitudes for k=1..8 (skip DC)
    # Since we are in Python, we can use numpy.fft for speed.
    # But to keep deterministic and simple, we compute manually for k=1..8.
    # Actually, we can use np.fft.rfft which is deterministic.
    # However, to avoid any non-determinism across numpy versions, we implement our own.
    # But numpy FFT is deterministic. We'll use it for simplicity.
    # We'll compute the magnitude of the first 8 non-DC bins.
    # fft = np.fft.rfft(x, axis=1)  # (n, 33)
    # mag = np.abs(fft[:, 1:9])     # (n, 8)
    # dom = mag.argmax(axis=1, keepdims=True).astype(np.float32)
    # feats.append(dom)
    # Let's skip DFT for now to keep features simple and fast in C.
    # Instead, add a feature: ratio of max diff to std (spike indicator)
    feats.append(feats[4] / (feats[1] + 1e-8))
    # 11. mean of positive diffs, 12. mean of negative diffs
    pos_diff = np.where(diff > 0, diff, 0).mean(axis=1, keepdims=True)
    neg_diff = np.where(diff < 0, diff, 0).mean(axis=1, keepdims=True)
    feats.append(pos_diff)
    feats.append(neg_diff)
    # Stack
    F = np.concatenate(feats, axis=1).astype(np.float32)
    return F

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    X = extract_features(X_bytes)
    n, n_feat = X.shape

    # Standardize features
    rng = np.random.default_rng(SEED)
    feat_mean = X.mean(axis=0, keepdims=True).astype(np.float32)
    feat_std = X.std(axis=0, keepdims=True).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    X = (X - feat_mean) / feat_std

    # MLP init
    k = n_feat
    H = N_HIDDEN
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            a1 = xb @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yb)
            # backward
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a1 <= 0] = 0
            gW1 = xb.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, n_feat, H, C)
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
/* label-featmlp inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0/1). */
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

/* Compute features from 64 bytes into float array 'feat' of size n_feat. */
static void compute_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd, int n_feat) {
    /* Convert to float */
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    /* 1. mean */
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;

    /* 2. std */
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);

    /* 3. min, 4. max */
    float xmin = xf[0], xmax = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < xmin) xmin = xf[i];
        if (xf[i] > xmax) xmax = xf[i];
    }

    /* first differences */
    float diff[63];
    float abs_diff[63];
    for (int i = 0; i < 63; i++) {
        diff[i] = xf[i+1] - xf[i];
        abs_diff[i] = fabsf(diff[i]);
    }
    /* 5. max absolute diff */
    float max_abs_diff = abs_diff[0];
    for (int i = 1; i < 63; i++) if (abs_diff[i] > max_abs_diff) max_abs_diff = abs_diff[i];
    /* 6. mean absolute diff */
    float mean_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) mean_abs_diff += abs_diff[i];
    mean_abs_diff /= 63.0f;

    /* 7. zero crossings of (x - mean) */
    int zc = 0;
    float prev = xf[0] - mean;
    for (int i = 1; i < 64; i++) {
        float cur = xf[i] - mean;
        if (prev * cur < 0) zc++;
        prev = cur;
    }

    /* 8. autocorr lag 1, 9. autocorr lag 2 */
    float num1 = 0.0f, num2 = 0.0f, den = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        den += d * d;
    }
    for (int i = 0; i < 63; i++) {
        num1 += (xf[i] - mean) * (xf[i+1] - mean);
    }
    for (int i = 0; i < 62; i++) {
        num2 += (xf[i] - mean) * (xf[i+2] - mean);
    }
    float ac1 = num1 / (den + 1e-8f);
    float ac2 = num2 / (den + 1e-8f);

    /* 10. ratio max_abs_diff / std */
    float ratio = max_abs_diff / (std + 1e-8f);

    /* 11. mean positive diff, 12. mean negative diff */
    float pos_sum = 0.0f, neg_sum = 0.0f;
    int pos_cnt = 0, neg_cnt = 0;
    for (int i = 0; i < 63; i++) {
        if (diff[i] > 0) { pos_sum += diff[i]; pos_cnt++; }
        else if (diff[i] < 0) { neg_sum += diff[i]; neg_cnt++; }
    }
    float mean_pos = pos_cnt ? pos_sum / pos_cnt : 0.0f;
    float mean_neg = neg_cnt ? neg_sum / neg_cnt : 0.0f;

    /* Assemble raw features (12) */
    float raw[12] = {mean, std, xmin, xmax, max_abs_diff, mean_abs_diff,
                     (float)zc, ac1, ac2, ratio, mean_pos, mean_neg};

    /* Standardize */
    for (int i = 0; i < n_feat; i++) {
        feat[i] = (raw[i] - fmean[i]) / fstd[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || H != 16 || n_feat != 12) { fprintf(stderr, "unexpected dims\n"); return 3; }

    /* Weights layout:
       magic(4), n_feat, H, C (16 bytes)
       feat_mean[n_feat], feat_std[n_feat] (2 * n_feat * 4)
       W1[n_feat][H], b1[H]
       W2[H][C], b2[C] */
    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += n_feat;
    const float *feat_std  = ptr; ptr += n_feat;
    const float *W1 = ptr; ptr += (long)n_feat * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += (long)H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat, feat_mean, feat_std, n_feat);

        /* hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < n_feat; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = logits[0] > logits[1] ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```