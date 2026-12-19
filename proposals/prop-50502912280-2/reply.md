```hypothesis
The anomaly types (spike, level shift, frequency change) are temporal patterns poorly captured by per-position linear models. Handcrafted features (mean, std, max diff, zero-crossing, autocorrelation) summarize these patterns in a few dimensions, allowing a tiny logistic regression to achieve higher accuracy with far fewer operations per item. If dev accuracy does not exceed label-linear, the feature set is insufficient or the linear model on raw bytes already captures the anomalies.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
BATCH = 64
MAX_EPOCHS_TUNE = 20
MAX_EPOCHS_FULL = 50
TUNE_FRAC = 0.2

MAGIC = 0x414E4F4D  # 'ANOM'
NUM_FEAT = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float64)
    feats = np.zeros((n, NUM_FEAT), dtype=np.float64)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std (population)
    feats[:, 1] = x.std(axis=1, ddof=0)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # 4: max absolute first difference
    diff = np.abs(x[:, 1:] - x[:, :-1])
    feats[:, 4] = diff.max(axis=1)
    # 5: zero-crossing rate of centered signal
    centered = x - feats[:, 0:1]
    signs = (centered >= 0).astype(np.int8)
    zc = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)
    feats[:, 5] = zc / 63.0
    # 6: mean absolute first difference
    feats[:, 6] = diff.mean(axis=1)
    # 7: autocorrelation at lag 1
    num = (centered[:, 1:] * centered[:, :-1]).sum(axis=1)
    den = (centered * centered).sum(axis=1)
    feats[:, 7] = np.where(den > 0, num / den, 0.0)
    return feats.astype(np.float32)

def train_logreg(Z, y, C, lr, l2, epochs, rng):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = z.T @ grad + l2 * W
            gb = grad.sum(axis=0)
            t += 1
            # Adam
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    scores = Z @ W + b
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Split tune (last 20%)
    tune_size = int(n * TUNE_FRAC)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    # Extract features on all data
    feats_all = extract_features(X)

    # Normalize features on training split
    feat_mean = feats_all[train_idx].mean(axis=0)
    feat_std = feats_all[train_idx].std(axis=0, ddof=0)
    feat_std[feat_std == 0] = 1.0
    Z_all = (feats_all - feat_mean) / feat_std

    # Hyperparameter search on tune split
    best_acc = -1.0
    best_lr, best_l2 = LR_GRID[0], L2_GRID[0]
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z_all[train_idx], y[train_idx], C, lr, l2, MAX_EPOCHS_TUNE, rng)
            acc = accuracy(Z_all[tune_idx], y[tune_idx], W, b)
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Retrain on full data with best hyperparameters
    feat_mean_full = feats_all.mean(axis=0)
    feat_std_full = feats_all.std(axis=0, ddof=0)
    feat_std_full[feat_std_full == 0] = 1.0
    Z_full = (feats_all - feat_mean_full) / feat_std_full
    W, b = train_logreg(Z_full, y, C, best_lr, best_l2, MAX_EPOCHS_FULL, rng)

    # Save weights: magic, num_feat, feat_mean[8], feat_std[8], bias[C], W[8][C]
    out = struct.pack("<2i", MAGIC, NUM_FEAT)
    out += feat_mean_full.astype("<f4").tobytes()
    out += feat_std_full.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void compute_features(const unsigned char *x, double *feat) {
    double vals[64];
    for (int i = 0; i < 64; i++) vals[i] = (double)x[i];
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += vals[i];
    mean /= 64.0;
    feat[0] = mean;

    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = vals[i] - mean; var += d * d; }
    feat[1] = sqrt(var / 64.0);

    double mx = vals[0], mn = vals[0];
    for (int i = 1; i < 64; i++) {
        if (vals[i] > mx) mx = vals[i];
        if (vals[i] < mn) mn = vals[i];
    }
    feat[2] = mx;
    feat[3] = mn;

    double max_abs_diff = 0.0, sum_abs_diff = 0.0;
    for (int i = 1; i < 64; i++) {
        double d = fabs(vals[i] - vals[i-1]);
        if (d > max_abs_diff) max_abs_diff = d;
        sum_abs_diff += d;
    }
    feat[4] = max_abs_diff;
    feat[6] = sum_abs_diff / 63.0;

    double centered[64];
    for (int i = 0; i < 64; i++) centered[i] = vals[i] - mean;
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        int s1 = centered[i] >= 0;
        int s0 = centered[i-1] >= 0;
        if (s1 != s0) zc++;
    }
    feat[5] = (double)zc / 63.0;

    double num = 0.0, den = 0.0;
    for (int i = 0; i < 64; i++) den += centered[i] * centered[i];
    for (int i = 1; i < 64; i++) num += centered[i] * centered[i-1];
    feat[7] = (den > 0.0) ? num / den : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int num_feat = hd[1];
    if (num_feat != 8) { fprintf(stderr, "unexpected num_feat %d\n", num_feat); return 3; }
    int C = 2;
    long expected = 12 + 8*4 + 8*4 + C*4 + num_feat*C*4; // magic(4) + num_feat(4) + mean[8]*4 + std[8]*4 + bias[2]*4 + W[8*2]*4
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(wb + 8);
    const float *feat_std  = feat_mean + 8;
    const float *bias      = feat_std + 8;
    const float *W         = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < num_feat; f++) {
            float norm = (feat_std[f] > 0.0f) ? (float)((feat[f] - feat_mean[f]) / feat_std[f]) : 0.0f;
            for (int c = 0; c < C; c++) scores[c] += norm * W[f * C + c];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```