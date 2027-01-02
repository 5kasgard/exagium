```hypothesis
Family: label-featmlp (handcrafted features + small MLP). The anomaly types (spike, level shift, frequency change) manifest strongly in global statistics (mean, variance, max diff, autocorrelation) rather than per-position patterns. A 16-feature vector fed to a 1-hidden-layer MLP (8 ReLU units) should capture these non-linear interactions better than a linear model on raw bytes, while remaining extremely fast at inference (only 16 features + tiny MLP). If dev accuracy does not exceed label-linear, the raw byte representation is already linearly separable for this task or the chosen features are insufficient.
```

```python
"""label-featmlp: handcrafted statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Features (16): mean, std, max, min, range, max|diff1|, mean|diff1|, max|diff2|, zero_crossings_diff1,
autocorr_lag1, autocorr_lag2, autocorr_lag4, frac_above_2std, frac_below_2std, entropy, mean_abs.
MLP: 16 -> 8 ReLU -> 2 softmax. Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x464D4C31, F, H, C; float32 feature_mean[F], feature_std[F], W1[F,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 8  # hidden units
F = 16  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32)
    # 1 mean
    feat[:, 0] = x.mean(axis=1)
    # 2 std
    feat[:, 1] = x.std(axis=1)
    # 3 max
    feat[:, 2] = x.max(axis=1)
    # 4 min
    feat[:, 3] = x.min(axis=1)
    # 5 range
    feat[:, 4] = feat[:, 2] - feat[:, 3]
    # first differences
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 6 max |diff1|
    feat[:, 5] = abs_diff1.max(axis=1)
    # 7 mean |diff1|
    feat[:, 6] = abs_diff1.mean(axis=1)
    # second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 8 max |diff2|
    feat[:, 7] = abs_diff2.max(axis=1)
    # 9 zero crossings of diff1
    prod = diff1[:, 1:] * diff1[:, :-1]
    feat[:, 8] = (prod < 0).sum(axis=1).astype(np.float32)
    # autocorrelations
    xc = x - feat[:, 0:1]
    var = (xc * xc).sum(axis=1) + 1e-8
    # lag 1
    feat[:, 9] = (xc[:, 1:] * xc[:, :-1]).sum(axis=1) / var
    # lag 2
    feat[:, 10] = (xc[:, 2:] * xc[:, :-2]).sum(axis=1) / var
    # lag 4
    feat[:, 11] = (xc[:, 4:] * xc[:, :-4]).sum(axis=1) / var
    # 12 frac above mean + 2*std
    std = feat[:, 1:2]
    upper = feat[:, 0:1] + 2 * std
    lower = feat[:, 0:1] - 2 * std
    feat[:, 12] = (x > upper).sum(axis=1).astype(np.float32) / 64.0
    # 13 frac below mean - 2*std
    feat[:, 13] = (x < lower).sum(axis=1).astype(np.float32) / 64.0
    # 14 entropy of byte histogram
    ent = np.zeros(n, dtype=np.float32)
    for i in range(n):
        hist = np.bincount(X[i], minlength=256).astype(np.float32)
        p = hist / 64.0
        p = p[p > 0]
        ent[i] = -(p * np.log(p)).sum()
    feat[:, 14] = ent
    # 15 mean absolute value (centered)
    feat[:, 15] = np.abs(xc).mean(axis=1)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    feat = compute_features(X)
    # normalize features
    f_mean = feat.mean(axis=0).astype(np.float32)
    f_std = feat.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((feat - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    assert k == F

    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, F, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp infer: ./infer weights.bin in.rec N
 * Computes 16 statistical features from 64-byte window, normalizes, runs MLP (16->8 ReLU->2), outputs argmax class. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (F * 2 + F * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += F;
    const float *f_std = p; p += F;
    const float *W1 = p; p += F * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float hidden[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = sqrtf(var > 0 ? var : 1e-8f);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;

        float max_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        float prev_diff = xi[1] - xi[0];
        float abs_prev = fabsf(prev_diff);
        max_diff1 = fmaxf(max_diff1, abs_prev);
        sum_abs_diff1 += abs_prev;
        float max_diff2 = 0.0f;
        int zero_cross = 0;
        for (int j = 2; j < 64; j++) {
            float diff = xi[j] - xi[j-1];
            float abs_diff = fabsf(diff);
            max_diff1 = fmaxf(max_diff1, abs_diff);
            sum_abs_diff1 += abs_diff;
            float diff2 = diff - prev_diff;
            float abs_diff2 = fabsf(diff2);
            max_diff2 = fmaxf(max_diff2, abs_diff2);
            if (diff * prev_diff < 0) zero_cross++;
            prev_diff = diff;
        }
        feat[5] = max_diff1;
        feat[6] = sum_abs_diff1 / 63.0f;
        feat[7] = max_diff2;
        feat[8] = (float)zero_cross;

        // autocorrelations
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - mean;
        float var_sum = 0.0f;
        for (int j = 0; j < 64; j++) var_sum += xc[j] * xc[j];
        if (var_sum == 0) var_sum = 1e-8f;
        float ac1 = 0, ac2 = 0, ac4 = 0;
        for (int j = 1; j < 64; j++) ac1 += xc[j] * xc[j-1];
        for (int j = 2; j < 64; j++) ac2 += xc[j] * xc[j-2];
        for (int j = 4; j < 64; j++) ac4 += xc[j] * xc[j-4];
        feat[9] = ac1 / var_sum;
        feat[10] = ac2 / var_sum;
        feat[11] = ac4 / var_sum;

        float upper = mean + 2 * std;
        float lower = mean - 2 * std;
        int cnt_up = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] > upper) cnt_up++;
            if (xi[j] < lower) cnt_low++;
        }
        feat[12] = cnt_up / 64.0f;
        feat[13] = cnt_low / 64.0f;

        // entropy
        int hist[256] = {0};
        for (int j = 0; j < 64; j++) hist[xi[j]]++;
        float ent = 0.0f;
        for (int b = 0; b < 256; b++) {
            if (hist[b]) {
                float p = hist[b] / 64.0f;
                ent -= p * logf(p);
            }
        }
        feat[14] = ent;

        // mean absolute centered
        float mean_abs = 0.0f;
        for (int j = 0; j < 64; j++) mean_abs += fabsf(xc[j]);
        feat[15] = mean_abs / 64.0f;

        // normalize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        // MLP forward: 16 -> 8 ReLU -> 2
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```