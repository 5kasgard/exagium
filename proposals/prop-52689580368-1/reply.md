```hypothesis
Family: label-featlog (feature-based logistic regression).  
Why: The anomalies (spike, level shift, frequency change) produce distinct signatures in simple time-series statistics (max diff, zero crossings, autocorrelation, spike count). A logistic regression on 8 handcrafted features should capture these non-linear patterns better than a linear model on raw bytes, while keeping inference extremely fast (only 8 features → 8×2 weights).  
Failure signal: If dev accuracy does not exceed label-linear, the chosen features are insufficiently discriminative for this anomaly types.
```

```python
"""Feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 8 time-series features per 64-byte window, normalizes them, trains binary logistic regression with Adam.
Weights format: magic 0x46454C31, int32 F, int32 C, int32 reserved; float32 mean[F], std[F], W[F][C], b[C]."""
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


def compute_features(X):  # X: (n, 64) uint8
    x = X.astype(np.float32)
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    maxv = x.max(axis=1)
    minv = x.min(axis=1)
    diff = np.abs(x[:, 1:] - x[:, :-1])
    max_abs_diff = diff.max(axis=1)
    xc = x - mean[:, None]
    zero_cross = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    autocorr1 = num / (den + 1e-8)
    spike_high = (x > (mean + 3 * std)[:, None]).sum(axis=1)
    spike_low = (x < (mean - 3 * std)[:, None]).sum(axis=1)
    spike_count = spike_high + spike_low
    feats = np.column_stack([mean, std, maxv, minv, max_abs_diff, zero_cross, autocorr1, spike_count])
    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    Z = compute_features(X_bytes)
    n, F = Z.shape
    rng = np.random.default_rng(SEED)
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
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
    magic = 0x46454C31  # "FEL1"
    out = struct.pack("<4i", magic, F, C, 0)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-based logistic regression inference for anomaly detection.
 * ./infer weights.bin in.rec N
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 8) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    long expected = 16 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], feat_norm[8], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0.0f, sum2 = 0.0f, maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);
        float max_abs_diff = 0.0f;
        int zero_cross = 0;
        float num_ac = 0.0f, den_ac = 0.0f;
        int spike_count = 0;
        float upper = mean + 3.0f * std;
        float lower = mean - 3.0f * std;
        for (int j = 0; j < 63; j++) {
            float diff = xi[j + 1] - xi[j];
            float ad = diff >= 0 ? diff : -diff;
            if (ad > max_abs_diff) max_abs_diff = ad;
            float c1 = xi[j] - mean;
            float c2 = xi[j + 1] - mean;
            if (c1 * c2 < 0) zero_cross++;
            num_ac += c1 * c2;
            den_ac += c1 * c1;
        }
        den_ac += (xi[63] - mean) * (xi[63] - mean);
        float autocorr1 = (den_ac > 0) ? num_ac / den_ac : 0.0f;
        for (int j = 0; j < 64; j++) {
            if (xi[j] > upper || xi[j] < lower) spike_count++;
        }
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = max_abs_diff;
        feat[5] = (float)zero_cross;
        feat[6] = autocorr1;
        feat[7] = (float)spike_count;
        for (int f = 0; f < F; f++) {
            feat_norm[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat_norm[f] * W[f * C + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```