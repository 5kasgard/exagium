```hypothesis
Family: statmlp (statistical features + small MLP). The anomalies (spike, level shift, frequency change) create distinct statistical signatures in 64-sample windows. Hand-crafted features (moments, differences, autocorrelations) capture these efficiently, and a tiny MLP adds non-linearity. If dev accuracy doesn't exceed label-linear by >0.5% or inference cost exceeds 10k instructions/item, the approach fails.
```

```python
"""statmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
N_FEATURES = 20
HIDDEN_SIZES = [16, 32, 64]
LRS = [1e-3, 3e-3]
L2S = [1e-4, 1e-5]
BATCH = 64
EPOCHS_TUNE = 30
EPOCHS_FULL = 100
SAMPLES_PER_EPOCH = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) float64
    n = X.shape[0]
    feats = np.zeros((n, N_FEATURES), dtype=np.float64)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        if sd == 0:
            sd = 1.0
        diff1 = x[1:] - x[:-1]
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = feats[i, 3] - feats[i, 2]
        feats[i, 5] = np.abs(diff1).mean()
        feats[i, 6] = np.abs(diff1).max()
        feats[i, 7] = diff2.mean()
        feats[i, 8] = np.abs(diff2).max()
        feats[i, 9] = x[:32].mean() - x[32:].mean()
        feats[i, 10] = x[:32].std() - x[32:].std()
        # autocorrelations
        xc = x - mu
        var = (xc * xc).sum()
        for lag, idx in [(1, 11), (2, 12), (3, 13), (4, 14)]:
            if var > 0:
                feats[i, idx] = (xc[:-lag] * xc[lag:]).sum() / var
            else:
                feats[i, idx] = 0.0
        # zero crossing rate
        feats[i, 15] = ((xc[:-1] * xc[1:]) < 0).sum() / 63.0
        feats[i, 16] = np.abs(x).mean()
        # skewness, kurtosis
        if sd > 0:
            z = (x - mu) / sd
            feats[i, 17] = (z**3).mean()
            feats[i, 18] = (z**4).mean() - 3.0
        else:
            feats[i, 17] = 0.0
            feats[i, 18] = 0.0
        feats[i, 19] = (x * x).mean()
    return feats

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def train_mlp(X, y, H, lr, l2, epochs, rng):
    n, d = X.shape
    C = 2
    # He init
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx].astype(np.float32)
            yb = y[idx]
            # forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # backward
            g = softmax_cross_entropy_grad(logits, yb)
            gW2 = h_relu.T @ g + l2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            gW1 = xb.T @ gh + l2 * W1
            gb1 = gh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def accuracy(X, y, params):
    W1, b1, W2, b2 = params
    h = np.maximum(X @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X_float = X_bytes.astype(np.float64)
    feats = compute_features(X_float)
    n = feats.shape[0]
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    # normalize on train split
    train_idx = idx[:split]
    tune_idx = idx[split:]
    feat_mean = feats[train_idx].mean(axis=0).astype(np.float32)
    feat_std = feats[train_idx].std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std
    X_train = feats_norm[train_idx].astype(np.float32)
    y_train = y[train_idx]
    X_tune = feats_norm[tune_idx].astype(np.float32)
    y_tune = y[tune_idx]

    best_acc = -1
    best_params = None
    best_cfg = None
    for H in HIDDEN_SIZES:
        for lr in LRS:
            for l2 in L2S:
                cfg_rng = np.random.default_rng(SEED)
                params = train_mlp(X_train, y_train, H, lr, l2, EPOCHS_TUNE, cfg_rng)
                acc = accuracy(X_tune, y_tune, params)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_cfg = (H, lr, l2)
    # retrain on all data
    H, lr, l2 = best_cfg
    feats_norm_all = (feats - feat_mean) / feat_std
    X_all = feats_norm_all.astype(np.float32)
    final_rng = np.random.default_rng(SEED)
    final_params = train_mlp(X_all, y, H, lr, l2, EPOCHS_FULL, final_rng)

    # save weights
    magic = 0x53544D4C  # "STML"
    W1, b1, W2, b2 = final_params
    out = struct.pack("<4i", magic, N_FEATURES, H, 2)
    out += feat_mean.tobytes() + feat_std.tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* statmlp infer: ./infer weights.bin in.rec N
 * Computes 20 statistical features, normalizes, runs 1-hidden-layer MLP. */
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

static void compute_features(const unsigned char *x, float *feats) {
    double xd[64];
    for (int i = 0; i < 64; i++) xd[i] = (double)x[i];
    double mu = 0.0;
    for (int i = 0; i < 64; i++) mu += xd[i];
    mu /= 64.0;
    double sd = 0.0;
    for (int i = 0; i < 64; i++) { double d = xd[i] - mu; sd += d * d; }
    sd = sqrt(sd / 64.0);
    if (sd == 0.0) sd = 1.0;
    double diff1[63], diff2[62];
    for (int i = 0; i < 63; i++) diff1[i] = xd[i+1] - xd[i];
    for (int i = 0; i < 62; i++) diff2[i] = xd[i+2] - 2.0*xd[i+1] + xd[i];
    feats[0] = (float)mu;
    feats[1] = (float)sd;
    double mn = xd[0], mx = xd[0];
    for (int i = 1; i < 64; i++) { if (xd[i] < mn) mn = xd[i]; if (xd[i] > mx) mx = xd[i]; }
    feats[2] = (float)mn;
    feats[3] = (float)mx;
    feats[4] = (float)(mx - mn);
    double sum_abs1 = 0.0, max_abs1 = 0.0;
    for (int i = 0; i < 63; i++) { double a = fabs(diff1[i]); sum_abs1 += a; if (a > max_abs1) max_abs1 = a; }
    feats[5] = (float)(sum_abs1 / 63.0);
    feats[6] = (float)max_abs1;
    double sum2 = 0.0, max_abs2 = 0.0;
    for (int i = 0; i < 62; i++) { sum2 += diff2[i]; double a = fabs(diff2[i]); if (a > max_abs2) max_abs2 = a; }
    feats[7] = (float)(sum2 / 62.0);
    feats[8] = (float)max_abs2;
    double mu1 = 0.0, mu2 = 0.0, sd1 = 0.0, sd2 = 0.0;
    for (int i = 0; i < 32; i++) mu1 += xd[i];
    for (int i = 32; i < 64; i++) mu2 += xd[i];
    mu1 /= 32.0; mu2 /= 32.0;
    for (int i = 0; i < 32; i++) { double d = xd[i] - mu1; sd1 += d*d; }
    for (int i = 32; i < 64; i++) { double d = xd[i] - mu2; sd2 += d*d; }
    sd1 = sqrt(sd1 / 32.0); sd2 = sqrt(sd2 / 32.0);
    feats[9] = (float)(mu1 - mu2);
    feats[10] = (float)(sd1 - sd2);
    double xc[64], var = 0.0;
    for (int i = 0; i < 64; i++) { xc[i] = xd[i] - mu; var += xc[i] * xc[i]; }
    for (int lag = 1; lag <= 4; lag++) {
        double ac = 0.0;
        for (int i = 0; i < 64 - lag; i++) ac += xc[i] * xc[i+lag];
        feats[10 + lag] = (var > 0.0) ? (float)(ac / var) : 0.0f;
    }
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0.0) zc++;
    feats[15] = (float)zc / 63.0f;
    double sum_abs = 0.0;
    for (int i = 0; i < 64; i++) sum_abs += fabs(xd[i]);
    feats[16] = (float)(sum_abs / 64.0);
    if (sd > 0.0) {
        double skew = 0.0, kurt = 0.0;
        for (int i = 0; i < 64; i++) {
            double z = xc[i] / sd;
            double z3 = z*z*z;
            skew += z3;
            kurt += z3*z;
        }
        feats[17] = (float)(skew / 64.0);
        feats[18] = (float)(kurt / 64.0 - 3.0);
    } else {
        feats[17] = 0.0f; feats[18] = 0.0f;
    }
    double energy = 0.0;
    for (int i = 0; i < 64; i++) energy += xd[i] * xd[i];
    feats[19] = (float)(energy / 64.0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (nfeat != 20 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * nfeat + (long)nfeat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + nfeat;
    const float *W1 = feat_std + nfeat;
    const float *b1 = W1 + (long)nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * nfeat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, features);
        for (int j = 0; j < nfeat; j++) {
            features[j] = (features[j] - feat_mean[j]) / feat_std[j];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < nfeat; j++) sum += features[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```