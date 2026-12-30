```hypothesis
We propose a time-series feature + tiny MLP model: extract 8 handcrafted features (mean, std, max abs diff, max abs 2nd diff, zero-crossing rate, lag-1 autocorr, min, max) from the 64-sample window, z-score them using training statistics, and classify with a 1-hidden-layer ReLU MLP (16 units). This directly targets the three anomaly types (spike, level shift, frequency change) with minimal compute. If dev accuracy ≤ label-linear (0.9695) or inference cost > 10k instructions/item, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split conceptually)
HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
N_FEAT = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes64):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes64.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(x):  # x: (64,) float32
    feats = np.empty(N_FEAT, np.float32)
    feats[0] = x.mean()
    feats[1] = x.std()
    feats[2] = x.max() - x.min()  # range
    d1 = np.diff(x)
    feats[3] = np.abs(d1).max()
    d2 = np.diff(d1)
    feats[4] = np.abs(d2).max()
    # zero crossings of d1
    feats[5] = np.sum((d1[:-1] * d1[1:]) < 0).astype(np.float32)
    # lag-1 autocorrelation
    xm = x - feats[0]
    num = np.sum(xm[:-1] * xm[1:])
    den = np.sum(xm * xm) + 1e-8
    feats[6] = num / den
    feats[7] = x.max()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    n = len(train_recs)
    assert all(len(r) == card["input"]["bytes"] for r in train_recs)
    # Dequantize and extract features
    X_feat = np.zeros((n, N_FEAT), np.float32)
    for i, rec in enumerate(train_recs):
        x = dequantize(np.frombuffer(rec, dtype=np.uint8))
        X_feat[i] = extract_features(x)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]

    # Normalize features on full training set (deterministic)
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-8
    Z = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    if HIDDEN:
        W1 = (rng.uniform(-1, 1, (N_FEAT, HIDDEN)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
        b1 = np.zeros(HIDDEN, np.float32)
        W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if HIDDEN:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W + b)
                grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    # Magic "TSF1" = 0x31465354
    out = struct.pack("<4i", 0x31465354, N_FEAT, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    if HIDDEN:
        out += params[0].astype("<f4").tobytes()  # W1
        out += params[1].astype("<f4").tobytes()  # b1
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    else:
        out += params[0].astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x31465354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], hidden = hd[2], C = hd[3];
    if (C != 2 || n_feat != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * (2 * n_feat + (hidden ? (n_feat * hidden + hidden + hidden * C + C) : (n_feat * C + C)));
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += n_feat;
    const float *feat_std = ptr; ptr += n_feat;
    const float *W1 = hidden ? ptr : NULL; if (hidden) ptr += n_feat * hidden;
    const float *b1 = hidden ? ptr : NULL; if (hidden) ptr += hidden;
    const float *W2 = hidden ? ptr : NULL; if (hidden) ptr += hidden * C;
    const float *b2 = hidden ? ptr : NULL; if (hidden) ptr += C;
    const float *W = hidden ? NULL : (ptr - (n_feat * C + C) + n_feat * C); // not used if hidden
    const float *b_lin = hidden ? NULL : (ptr - C); // not used if hidden

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(n_feat * sizeof(float));
    float *hidden_buf = hidden ? malloc(hidden * sizeof(float)) : NULL;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize and compute features
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 1e9f, maxv = -1e9f;
        float prev = 0.0f, prev2 = 0.0f;
        float max_abs_d1 = 0.0f, max_abs_d2 = 0.0f;
        int zero_cross = 0;
        float *x_f = (float *)alloca(64 * sizeof(float));
        for (int j = 0; j < 64; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            x_f[j] = val;
            sum += val;
            if (val < minv) minv = val;
            if (val > maxv) maxv = val;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float diff = x_f[j] - mean;
            sum2 += diff * diff;
        }
        float std = sqrtf(sum2 / 64.0f + 1e-8f);

        // first and second differences
        float d1_prev = x_f[1] - x_f[0];
        max_abs_d1 = fabsf(d1_prev);
        for (int j = 1; j < 63; j++) {
            float d1 = x_f[j+1] - x_f[j];
            float ad1 = fabsf(d1);
            if (ad1 > max_abs_d1) max_abs_d1 = ad1;
            if (d1_prev * d1 < 0.0f) zero_cross++;
            d1_prev = d1;
        }
        float d2_prev = x_f[2] - 2*x_f[1] + x_f[0];
        max_abs_d2 = fabsf(d2_prev);
        for (int j = 1; j < 62; j++) {
            float d2 = x_f[j+2] - 2*x_f[j+1] + x_f[j];
            float ad2 = fabsf(d2);
            if (ad2 > max_abs_d2) max_abs_d2 = ad2;
        }

        // lag-1 autocorrelation
        float num = 0.0f, den = sum2 + 1e-8f;
        for (int j = 0; j < 63; j++) {
            num += (x_f[j] - mean) * (x_f[j+1] - mean);
        }
        float autocorr = num / den;

        // Normalize features
        feat[0] = (mean - feat_mean[0]) / feat_std[0];
        feat[1] = (std - feat_mean[1]) / feat_std[1];
        feat[2] = ((maxv - minv) - feat_mean[2]) / feat_std[2];
        feat[3] = (max_abs_d1 - feat_mean[3]) / feat_std[3];
        feat[4] = (max_abs_d2 - feat_mean[4]) / feat_std[4];
        feat[5] = (zero_cross - feat_mean[5]) / feat_std[5];
        feat[6] = (autocorr - feat_mean[6]) / feat_std[6];
        feat[7] = (maxv - feat_mean[7]) / feat_std[7];

        // Forward pass
        if (hidden) {
            for (int h = 0; h < hidden; h++) {
                float acc = b1[h];
                for (int f = 0; f < n_feat; f++) acc += feat[f] * W1[f * hidden + h];
                hidden_buf[h] = acc > 0.0f ? acc : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int h = 0; h < hidden; h++) acc += hidden_buf[h] * W2[h * C + c];
                scores[c] = acc;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float acc = b_lin[c];
                for (int f = 0; f < n_feat; f++) acc += feat[f] * W[f * C + c];
                scores[c] = acc;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```