```hypothesis
Family: statfeat (statistical feature extraction + linear model).
Why: The data are 64-sample quantized sinusoids with three anomaly types (spike, level shift, frequency change). Handcrafted time-domain features (mean, std, max, min, spike counts, half-window means, zero-crossings, autocorrelations, differences) directly capture these anomalies. A linear model on 20 such features is extremely fast at inference (no convolutions, no hidden layers) and has proven strong on similar tasks (anofeat reached 0.9815). This should beat label-linear (0.9695) by using domain-appropriate features while staying cheaper than CNNs.
Failure signal: If dev accuracy ≤ 0.9695, the features are insufficient or the linear model cannot separate the classes.
```

```python
"""statfeat: statistical features + linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
MAGIC = 0x53544146  # "STAF"
NFEAT = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(bytes_arr):
    """bytes_arr: length-64 bytes object or array of uint8 -> 20 float32 features."""
    f = np.array(bytes_arr, dtype=np.float32)
    n = f.shape[0]
    mean = f.mean()
    std = f.std()
    if std == 0:
        std = 1.0
    f_centered = f - mean
    # 1 mean, 2 std, 3 max, 4 min, 5 range
    feat = [
        mean, std, f.max(), f.min(), f.max() - f.min(),
    ]
    # 6 spike high, 7 spike low (|z|>3)
    z = f_centered / std
    feat.append(np.sum(z > 3.0))
    feat.append(np.sum(z < -3.0))
    # 8 mean first half, 9 mean second half, 10 diff
    half = n // 2
    mean_first = f[:half].mean()
    mean_last = f[half:].mean()
    feat.append(mean_first)
    feat.append(mean_last)
    feat.append(mean_first - mean_last)
    # 11 zero-crossing rate (on centered)
    zc = np.sum(f_centered[:-1] * f_centered[1:] < 0)
    feat.append(zc / (n - 1))
    # 12 autocorr lag1, 13 lag2, 14 lag3
    var = np.sum(f_centered ** 2)
    if var == 0:
        feat.extend([0.0, 0.0, 0.0])
    else:
        for lag in (1, 2, 3):
            if lag < n:
                ac = np.sum(f_centered[:-lag] * f_centered[lag:]) / var
            else:
                ac = 0.0
            feat.append(ac)
    # 15 max abs diff, 16 total variation
    diff = np.abs(f[1:] - f[:-1])
    feat.append(diff.max())
    feat.append(diff.sum())
    # 17 mean abs, 18 energy
    feat.append(np.abs(f).mean())
    feat.append(np.mean(f ** 2))
    # 19 std first half, 20 std last half
    feat.append(f[:half].std())
    feat.append(f[half:].std())
    return np.array(feat, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)
    C = card["classes"]
    # compute features for all
    F = np.stack([compute_features(b) for b in X_bytes])  # (n, 20)
    # split last 20% for tuning
    split = n - n // 5
    F_train, F_val = F[:split], F[split:]
    y_train, y_val = y[:split], y[split:]
    # normalize on train
    f_mean = F_train.mean(axis=0)
    f_std = F_train.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z_train = (F_train - f_mean) / f_std
    Z_val = (F_val - f_mean) / f_std
    # linear model
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc, best_W, best_b, best_epoch = -1, None, None, 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train)))):
        order = rng.permutation(len(y_train))
        for s in range(0, len(y_train), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss gradient
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            # gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        val_logits = Z_val @ W + b
        val_pred = val_logits.argmax(axis=1)
        acc = (val_pred == y_val).mean()
        if acc > best_acc:
            best_acc, best_W, best_b, best_epoch = acc, W.copy(), b.copy(), epoch + 1
    # retrain on all data for best_epoch epochs
    Z_all = (F - f_mean) / f_std
    W, b = (rng.uniform(-1, 1, (NFEAT, C)) * math.sqrt(6.0 / NFEAT)).astype(np.float32), np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # recompute normalization on all data for final export
    f_mean_all = F.mean(axis=0)
    f_std_all = F.std(axis=0)
    f_std_all[f_std_all == 0] = 1.0
    # write weights.bin
    # magic, nfeat, nclasses, f_mean[20], f_std[20], W[20*2], b[2]
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += f_mean_all.astype("<f4").tobytes()
    out += f_std_all.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* statfeat inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53544146) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (nfeat != 20 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12L + 4L * (2 * nfeat + nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + nfeat;
    const float *W = f_std + nfeat;
    const float *b = W + nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* compute 20 features */
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);
        if (std == 0.0f) std = 1.0f;
        float f0 = mean;
        float f1 = std;
        float f2 = maxv;
        float f3 = minv;
        float f4 = maxv - minv;
        int spike_high = 0, spike_low = 0;
        float mean_first = 0.0f, mean_last = 0.0f;
        for (int j = 0; j < 32; j++) mean_first += (float)xi[j];
        for (int j = 32; j < 64; j++) mean_last += (float)xi[j];
        mean_first /= 32.0f; mean_last /= 32.0f;
        float f5 = mean_first;
        float f6 = mean_last;
        float f7 = mean_first - mean_last;
        int zc = 0;
        float var = sum2;
        float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
        if (var > 0.0f) {
            for (int j = 1; j < 64; j++) {
                float d1 = (float)xi[j] - mean;
                float d0 = (float)xi[j-1] - mean;
                if (d1 * d0 < 0.0f) zc++;
                if (j >= 1) ac1 += d0 * d1;
                if (j >= 2) ac2 += ((float)xi[j-2] - mean) * d1;
                if (j >= 3) ac3 += ((float)xi[j-3] - mean) * d1;
            }
            ac1 /= var; ac2 /= var; ac3 /= var;
        }
        float f8 = (float)zc / 63.0f;
        float f9 = ac1;
        float f10 = ac2;
        float f11 = ac3;
        float max_abs_diff = 0.0f, total_var = 0.0f;
        float sum_abs = 0.0f, energy = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum_abs += fabsf(v);
            energy += v * v;
            if (j > 0) {
                float diff = fabsf(v - (float)xi[j-1]);
                if (diff > max_abs_diff) max_abs_diff = diff;
                total_var += diff;
            }
            float z = v / std - mean / std; /* (v - mean)/std */
            if (z > 3.0f) spike_high++;
            if (z < -3.0f) spike_low++;
        }
        float f12 = (float)spike_high;
        float f13 = (float)spike_low;
        float f14 = max_abs_diff;
        float f15 = total_var;
        float f16 = sum_abs / 64.0f;
        float f17 = energy / 64.0f;
        /* std first half, std last half */
        float var_first = 0.0f, var_last = 0.0f;
        for (int j = 0; j < 32; j++) {
            float d = (float)xi[j] - mean_first;
            var_first += d * d;
        }
        for (int j = 32; j < 64; j++) {
            float d = (float)xi[j] - mean_last;
            var_last += d * d;
        }
        float f18 = sqrtf(var_first / 32.0f);
        float f19 = sqrtf(var_last / 32.0f);
        feat[0] = f0; feat[1] = f1; feat[2] = f2; feat[3] = f3; feat[4] = f4;
        feat[5] = f5; feat[6] = f6; feat[7] = f7; feat[8] = f8; feat[9] = f9;
        feat[10] = f10; feat[11] = f11; feat[12] = f12; feat[13] = f13; feat[14] = f14;
        feat[15] = f15; feat[16] = f16; feat[17] = f17; feat[18] = f18; feat[19] = f19;
        /* normalize */
        for (int j = 0; j < 20; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        /* linear */
        float logit0 = b[0], logit1 = b[1];
        for (int j = 0; j < 20; j++) {
            logit0 += feat[j] * W[j * 2 + 0];
            logit1 += feat[j] * W[j * 2 + 1];
        }
        unsigned char best = (logit1 > logit0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```