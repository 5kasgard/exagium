```hypothesis
Family: label-temporal (linear on engineered temporal features). Anomalies (spikes ±8σ, level shifts +6σ, frequency changes) manifest strongly in difference statistics; per-byte linear models ignore temporal structure. 18 features (moments of signal, 1st/2nd differences, spike indicators, zero-crossings) capture these signatures. A linear model on standardized features should exceed label-linear accuracy with far fewer parameters (18×2 vs 64×256×2) and lower inference cost. Failure: dev accuracy ≤ label-linear or instructions/item ≥ label-linear.
```

```python
"""label-temporal: linear classifier on engineered temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy, single thread. Features: moments of signal, 1st/2nd differences,
spike indicators, zero-crossing rate. Logistic regression via Adam (lr=3e-3, L2=1e-4, batch=64).
Weights format: magic(0x54454D31), n_feat, n_class, reserved; float32 mean[n_feat], std[n_feat], W[n_feat,n_class], b[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # "TEM1"
N_FEAT = 18


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8
    x = x.astype(np.float32) - 127.5  # center
    f = np.empty(N_FEAT, np.float32)
    f[0] = x.mean()
    f[1] = x.std()
    f[2] = x.min()
    f[3] = x.max()
    d1 = np.diff(x)  # 63
    f[4] = d1.mean()
    f[5] = d1.std()
    f[6] = d1.min()
    f[7] = d1.max()
    f[8] = np.abs(d1).max()
    f[9] = np.abs(d1).mean()
    d1_std = d1.std() or 1.0
    f[10] = (np.abs(d1) > 2 * d1_std).mean()
    d2 = np.diff(d1)  # 62
    f[11] = d2.mean()
    f[12] = d2.std()
    f[13] = d2.min()
    f[14] = d2.max()
    f[15] = np.abs(d2).max()
    f[16] = np.abs(d2).mean()
    d2_std = d2.std() or 1.0
    f[17] = (np.abs(d2) > 2 * d2_std).mean()
    # zero-crossing rate of d1 (feature 17 overwritten, add as 18th? N_FEAT=18 so last is index 17)
    # Actually we have 18 features (0..17). Let's put ZCR at 17 and spike2 at 16? No, keep as is.
    # The above uses 18 features (0-17). ZCR not included. Let's replace feature 17 with ZCR.
    signs = np.sign(d1)
    zc = ((signs[:-1] * signs[1:]) < 0).sum() / max(1, len(signs) - 1)
    f[17] = zc
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Extract features
    X = np.stack([extract_features(X_bytes[i]) for i in range(n)]).astype(np.float32)

    # Standardize features on training set
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, N_FEAT, C, 0)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Output: 1-byte class (0/1). Features: 18 temporal stats.
 * Weights: magic(0x54454D31), n_feat, n_class, reserved; float32 mean[n_feat], std[n_feat], W[n_feat,n_class], b[n_class]. */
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

static void extract_features(const unsigned char *x, float *f) {
    /* x: 64 bytes. Compute 18 features (centered by -127.5). */
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i] - 127.5f;

    float sum = 0, sum2 = 0, mn = xf[0], mx = xf[0];
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum2 += v * v;
        if (v < mn) mn = v; if (v > mx) mx = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));
    f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx;

    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = xf[i + 1] - xf[i];
    sum = 0; sum2 = 0; mn = d1[0]; mx = d1[0]; float max_abs = fabsf(d1[0]); float sum_abs = max_abs;
    for (int i = 0; i < 63; i++) {
        float v = d1[i];
        sum += v; sum2 += v * v;
        if (v < mn) mn = v; if (v > mx) mx = v;
        float av = fabsf(v);
        if (av > max_abs) max_abs = av;
        sum_abs += av;
    }
    mean = sum / 63.0f;
    std = sqrtf(fmaxf(0.0f, sum2 / 63.0f - mean * mean));
    f[4] = mean; f[5] = std; f[6] = mn; f[7] = mx; f[8] = max_abs; f[9] = sum_abs / 63.0f;
    float thresh1 = 2.0f * std;
    int spike1 = 0;
    for (int i = 0; i < 63; i++) if (fabsf(d1[i]) > thresh1) spike1++;
    f[10] = (float)spike1 / 63.0f;

    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    sum = 0; sum2 = 0; mn = d2[0]; mx = d2[0]; max_abs = fabsf(d2[0]); sum_abs = max_abs;
    for (int i = 0; i < 62; i++) {
        float v = d2[i];
        sum += v; sum2 += v * v;
        if (v < mn) mn = v; if (v > mx) mx = v;
        float av = fabsf(v);
        if (av > max_abs) max_abs = av;
        sum_abs += av;
    }
    mean = sum / 62.0f;
    std = sqrtf(fmaxf(0.0f, sum2 / 62.0f - mean * mean));
    f[11] = mean; f[12] = std; f[13] = mn; f[14] = mx; f[15] = max_abs; f[16] = sum_abs / 62.0f;
    float thresh2 = 2.0f * std;
    int spike2 = 0;
    for (int i = 0; i < 62; i++) if (fabsf(d2[i]) > thresh2) spike2++;
    f[17] = (float)spike2 / 62.0f; /* will be overwritten by ZCR below */

    /* Zero-crossing rate of d1 (feature 17) */
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        float a = d1[i], b = d1[i + 1];
        if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
    }
    f[17] = (float)zc / 62.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 18 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * n_feat + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W         = feat_std + n_feat;
    const float *b         = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[18], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, f);
        for (int j = 0; j < n_feat; j++) f[j] = (f[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < n_feat; j++) sum += f[j] * W[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```