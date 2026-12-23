```hypothesis
Family: label-stat. Logistic regression on 10 handcrafted statistical features (mean, std, min, max, range, mean|diff|, max|diff|, zero-crossings, lag-1 autocorr, 2nd-diff energy).
Why: Anomalies are spikes, level shifts, frequency changes; these features directly capture such patterns with far fewer parameters than per-byte linear model.
Failure: If dev accuracy <= label-linear, or inference instructions per item not substantially lower.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array of length 64
    x = x.astype(np.float32)
    n = len(x)
    # 1 mean
    mean = x.mean()
    # 2 std
    std = x.std(ddof=0)
    # 3 min
    minv = x.min()
    # 4 max
    maxv = x.max()
    # 5 range
    rangev = maxv - minv
    # 6 mean absolute first difference
    diff = np.abs(x[1:] - x[:-1])
    mean_abs_diff = diff.mean()
    # 7 max absolute first difference
    max_abs_diff = diff.max()
    # 8 zero crossings of first difference
    diff_signed = x[1:] - x[:-1]
    zero_cross = np.sum((diff_signed[:-1] * diff_signed[1:]) < 0)
    # 9 autocorrelation at lag 1
    x_centered = x - mean
    if np.sum(x_centered**2) > 0:
        autocorr = np.sum(x_centered[1:] * x_centered[:-1]) / np.sum(x_centered**2)
    else:
        autocorr = 0.0
    # 10 energy of second difference
    second_diff = x[2:] - 2*x[1:-1] + x[:-2]
    energy_2nd = np.sum(second_diff**2)
    return np.array([mean, std, minv, maxv, rangev, mean_abs_diff, max_abs_diff,
                     zero_cross, autocorr, energy_2nd], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X = np.stack([np.frombuffer(r, dtype=np.uint8) for r in train_recs])  # (n, 64)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    n = X.shape[0]
    # Compute features
    feats = np.stack([compute_features(X[i]) for i in range(n)])  # (n, 10)
    # Normalize features
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std  # (n, 10)
    C = card["classes"]
    k = Z.shape[1]
    rng = np.random.default_rng(SEED)
    # Linear model
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss gradient
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            # gradients
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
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
    magic = 0x53544154  # "STAT"
    num_feats = 10
    num_classes = C
    out = struct.pack("<4i", magic, num_feats, num_classes, 0)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);

    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float rangev = maxv - minv;

    float mean_abs_diff = 0.0f;
    float max_abs_diff = 0.0f;
    float diff_signed[63];
    for (int i = 0; i < 63; i++) {
        float d = x[i+1] - x[i];
        float ad = fabsf(d);
        mean_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
        diff_signed[i] = d;
    }
    mean_abs_diff /= 63.0f;

    int zero_cross = 0;
    for (int i = 0; i < 62; i++) {
        if (diff_signed[i] * diff_signed[i+1] < 0.0f) zero_cross++;
    }

    float autocorr_num = 0.0f, autocorr_den = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        autocorr_den += d * d;
    }
    float autocorr = 0.0f;
    if (autocorr_den > 0.0f) {
        for (int i = 0; i < 63; i++) {
            autocorr_num += (x[i+1] - mean) * (x[i] - mean);
        }
        autocorr = autocorr_num / autocorr_den;
    }

    float energy_2nd = 0.0f;
    for (int i = 0; i < 62; i++) {
        float sd = x[i+2] - 2.0f * x[i+1] + x[i];
        energy_2nd += sd * sd;
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = rangev;
    feat[5] = mean_abs_diff;
    feat[6] = max_abs_diff;
    feat[7] = (float)zero_cross;
    feat[8] = autocorr;
    feat[9] = energy_2nd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_feats = hd[1];
    int num_classes = hd[2];
    if (num_feats != 10 || num_classes != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    if (nw != 184) { fprintf(stderr, "bad weights size %ld != 184\n", nw); return 3; }
    float *feat_mean = (float *)(hd + 4);
    float *feat_std = feat_mean + 10;
    float *W = feat_std + 10;
    float *b = W + 20;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float norm_feat[10];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 10; j++) {
            norm_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 10; j++) {
                s += norm_feat[j] * W[j * 2 + c];
            }
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```