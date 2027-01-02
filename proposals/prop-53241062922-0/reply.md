```hypothesis
Family: statlinear – a linear model on 6 hand-crafted statistical features (mean, std, max |Δ|, max |Δ²|, lag-1 autocorrelation, saturation fraction) computed from the 64-byte window. These features directly target the three anomaly types (spike, level shift, frequency change) and are extremely cheap to compute in C. A logistic regression on 6 features has ~12 parameters, so inference is a few hundred FLOPs. If dev accuracy does not exceed 0.988 (current best) or latency is not well below 10k instructions, the approach fails.
```

```python
"""statlinear: linear model on 6 statistical features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic 0x53544C31 ('STL1')
  int32  d=64 (input bytes, fixed)
  int32  F=6  (number of features)
  int32  C=2  (classes)
  float32 feature_mean[F]
  float32 feature_std[F]
  float32 weight[F*C]   (row-major: feature major, class minor)
  float32 bias[C]
"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 6  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:,0] = x.mean(axis=1)
    # 1: std
    feats[:,1] = x.std(axis=1)
    # 2: max absolute first difference
    diff1 = np.abs(x[:,1:] - x[:,:-1])
    feats[:,2] = diff1.max(axis=1)
    # 3: max absolute second difference
    diff2 = np.abs(x[:,2:] - 2*x[:,1:-1] + x[:,:-2])
    feats[:,3] = diff2.max(axis=1)
    # 4: lag-1 autocorrelation (normalized)
    x0 = x[:,:-1]
    x1 = x[:,1:]
    num = (x0 * x1).sum(axis=1)
    den = np.sqrt((x0*x0).sum(axis=1) * (x1*x1).sum(axis=1)) + 1e-8
    feats[:,4] = num / den
    # 5: saturation fraction (bytes == 0 or 255)
    feats[:,5] = ((x == 0) | (x == 255)).mean(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    Z = compute_features(X_bytes)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features on training set
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: (F, C)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)

            grad_W = z.T @ grad + L2 * W  # (F, C)
            grad_b = grad.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x53544C31, 64, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* statlinear inference: ./infer weights.bin in.rec N
 * Computes 6 statistical features from 64-byte window, standardizes, linear score, argmax. */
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
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 6 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *W    = std + F;          // [F][C] row-major
    const float *bias = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features in float
        float sum = 0.0f, sum2 = 0.0f;
        float max_d1 = 0.0f, max_d2 = 0.0f;
        float ac_num = 0.0f, ac_den0 = 0.0f, ac_den1 = 0.0f;
        int sat = 0;

        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v == 0.0f || v == 255.0f) sat++;
        }
        float mu = sum / 64.0f;
        float var = sum2 / 64.0f - mu * mu;
        float sigma = var > 0 ? sqrtf(var) : 1.0f;

        // first and second differences, autocorrelation
        float prev = xi[0], prev2 = 0;
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            float d1 = fabsf(cur - prev);
            if (d1 > max_d1) max_d1 = d1;
            ac_num += prev * cur;
            ac_den0 += prev * prev;
            ac_den1 += cur * cur;
            if (j >= 2) {
                float d2 = fabsf(cur - 2.0f * prev + prev2);
                if (d2 > max_d2) max_d2 = d2;
            }
            prev2 = prev;
            prev = cur;
        }
        float ac = ac_num / (sqrtf(ac_den0 * ac_den1) + 1e-8f);

        feat[0] = (mu - mean[0]) / std[0];
        feat[1] = (sigma - mean[1]) / std[1];
        feat[2] = (max_d1 - mean[2]) / std[2];
        feat[3] = (max_d2 - mean[3]) / std[3];
        feat[4] = (ac - mean[4]) / std[4];
        feat[5] = ((sat / 64.0f) - mean[5]) / std[5];

        // Linear score
        score[0] = bias[0]; score[1] = bias[1];
        for (int f = 0; f < F; f++) {
            score[0] += feat[f] * W[f * C + 0];
            score[1] += feat[f] * W[f * C + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```