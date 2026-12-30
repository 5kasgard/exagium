```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into 64-sample sinusoids.
A linear model on raw bytes cannot easily capture these temporal patterns.
Handcrafted features (statistics of 1st/2nd differences) isolate these anomalies.
A tiny MLP (8 hidden units) on 15 features should beat label-linear with far fewer ops.
Failure would mean the raw bytes already contain linearly separable information or the features are insufficient.
```

```python
"""feat-temp: temporal features + small MLP for anomaly detection.
Features: mean, std of signal; mean, std, max, min, energy, zero-cross of 1st diff;
          mean, std, max, min, energy, zero-cross of 2nd diff (15 total).
MLP: 15 -> 8 ReLU -> 2. Adam, L2, deterministic. Weights: magic 0x54454D50, then
n_feat, n_hidden, n_class; float32 mean[15], std[15], W1[15*8], b1[8], W2[8*2], b2[2]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 15) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    # 1st diff (63)
    d1 = x[:, 1:] - x[:, :-1]
    # 2nd diff (62)
    d2 = d1[:, 1:] - d1[:, :-1]

    feats = np.empty((n, 15), np.float32)
    # signal
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    # 1st diff stats
    feats[:, 2] = d1.mean(axis=1)
    feats[:, 3] = d1.std(axis=1)
    feats[:, 4] = d1.max(axis=1)
    feats[:, 5] = d1.min(axis=1)
    feats[:, 6] = (d1 * d1).sum(axis=1)
    # zero-cross rate of d1
    zc1 = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)
    feats[:, 7] = zc1 / 62.0
    # 2nd diff stats
    feats[:, 8] = d2.mean(axis=1)
    feats[:, 9] = d2.std(axis=1)
    feats[:, 10] = d2.max(axis=1)
    feats[:, 11] = d2.min(axis=1)
    feats[:, 12] = (d2 * d2).sum(axis=1)
    # zero-cross rate of d2
    zc2 = ((d2[:, 1:] * d2[:, :-1]) < 0).sum(axis=1)
    feats[:, 13] = zc2 / 60.0
    # placeholder for future use
    feats[:, 14] = 0.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_raw)  # (n, 15)
    n, k = Z.shape

    # standardize on training set
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0)
            g = softmax_grad(h @ W2 + b2, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x54454D50  # 'TEMP'
    out = struct.pack("<4I", magic, k, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-temp infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1). */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54454D50) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 15 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * n_feat + n_feat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + n_feat;
    const float *W1   = std  + n_feat;
    const float *b1   = W1   + (long)n_feat * H;
    const float *W2   = b1   + H;
    const float *b2   = W2   + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15], hidden[8], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 1st diff */
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        /* 2nd diff */
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        /* features */
        float sum = 0, sum2 = 0;
        for (int j = 0; j < 64; j++) { sum += xf[j]; sum2 += xf[j]*xf[j]; }
        feat[0] = sum / 64.0f;
        feat[1] = sqrtf(sum2/64.0f - feat[0]*feat[0]);

        sum = sum2 = 0;
        float max1 = -1e9, min1 = 1e9, energy1 = 0;
        for (int j = 0; j < 63; j++) {
            sum += d1[j]; sum2 += d1[j]*d1[j];
            if (d1[j] > max1) max1 = d1[j];
            if (d1[j] < min1) min1 = d1[j];
            energy1 += d1[j]*d1[j];
        }
        feat[2] = sum / 63.0f;
        feat[3] = sqrtf(sum2/63.0f - feat[2]*feat[2]);
        feat[4] = max1;
        feat[5] = min1;
        feat[6] = energy1;
        int zc1 = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc1++;
        feat[7] = zc1 / 62.0f;

        sum = sum2 = 0;
        float max2 = -1e9, min2 = 1e9, energy2 = 0;
        for (int j = 0; j < 62; j++) {
            sum += d2[j]; sum2 += d2[j]*d2[j];
            if (d2[j] > max2) max2 = d2[j];
            if (d2[j] < min2) min2 = d2[j];
            energy2 += d2[j]*d2[j];
        }
        feat[8] = sum / 62.0f;
        feat[9] = sqrtf(sum2/62.0f - feat[8]*feat[8]);
        feat[10] = max2;
        feat[11] = min2;
        feat[12] = energy2;
        int zc2 = 0;
        for (int j = 0; j < 61; j++) if (d2[j] * d2[j+1] < 0) zc2++;
        feat[13] = zc2 / 60.0f;
        feat[14] = 0.0f;

        /* standardize */
        for (int j = 0; j < 15; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        /* hidden layer */
        for (int h = 0; h < 8; h++) {
            float acc = b1[h];
            for (int j = 0; j < 15; j++) acc += feat[j] * W1[j * 8 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }

        /* output */
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 8; h++) acc += hidden[h] * W2[h * 2 + c];
            scores[c] = acc;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```