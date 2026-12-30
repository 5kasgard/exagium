```hypothesis
Family: label-anomfeat (hand-crafted temporal features + tiny MLP).
Why: The anomalies (spikes, level shifts, frequency changes) create distinct signatures in differences,
autocorrelations, and saturation counts that a linear model on raw bytes cannot capture efficiently.
A 15-feature statistic (mean, std, diff stats, saturation counts, autocorr lags 1-2, zero-crossings,
2nd-diff stats) summarizes each 64-sample window; a 16-unit ReLU MLP on top separates classes.
This should beat label-linear on accuracy while keeping inference extremely fast (single pass, tiny MLP).
Failure mode: if features are insufficiently discriminative or MLP overfits the 10% anomaly rate,
dev accuracy will not exceed label-linear.
```
```python
"""label-anomfeat: temporal feature extractor + 2-layer MLP for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single-thread, stdlib+numpy only.
Weights format: magic(0x54414546), n_feat, hidden, n_class; float32 mean[15], std[15], W1[15*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 42
HIDDEN = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 200000
MAX_EPOCHS = 200
EPS = 1e-8

MAGIC = 0x54414546  # "FEAT" little-endian
N_FEAT = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 15) float32"""
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0: mean, 1: std
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)

    # first differences: (n, 63)
    dx = x[:, 1:] - x[:, :-1]
    # 2: mean_dx, 3: std_dx, 4: max_dx, 5: min_dx
    feats[:, 2] = dx.mean(axis=1)
    feats[:, 3] = dx.std(axis=1)
    feats[:, 4] = dx.max(axis=1)
    feats[:, 5] = dx.min(axis=1)

    # 6: count==0, 7: count==255, 8: count>200, 9: count<55
    feats[:, 6] = (X == 0).sum(axis=1)
    feats[:, 7] = (X == 255).sum(axis=1)
    feats[:, 8] = (X > 200).sum(axis=1)
    feats[:, 9] = (X < 55).sum(axis=1)

    # autocorr lag 1, 2 of dx
    dx2 = dx * dx
    denom = dx2.sum(axis=1) + EPS
    ac1_num = (dx[:, :-1] * dx[:, 1:]).sum(axis=1)
    ac2_num = (dx[:, :-2] * dx[:, 2:]).sum(axis=1)
    feats[:, 10] = ac1_num / denom
    feats[:, 11] = ac2_num / denom

    # 12: zero crossings of dx
    feats[:, 12] = (dx[:, :-1] * dx[:, 1:] < 0).sum(axis=1)

    # second differences: (n, 62)
    ddx = dx[:, 1:] - dx[:, :-1]
    feats[:, 13] = ddx.mean(axis=1)
    feats[:, 14] = ddx.std(axis=1)

    return feats


def softmax_cross_entropy_grad(logits, y):
    """logits: (b, C), y: (b,) -> grad (b, C)"""
    b = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(b), y] -= 1.0
    return probs / b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # features
    Z = extract_features(X).astype(np.float32)

    # standardize on train
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std < EPS] = 1.0
    Z = (Z - feat_mean) / feat_std

    # MLP init
    rng = np.random.default_rng(SEED)
    k = N_FEAT
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # grad
            g = softmax_cross_entropy_grad(logits, yy)  # (b, C)
            gW2 = h_relu.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            gW1 = z.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)

            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4I", MAGIC, N_FEAT, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat infer: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes 15 temporal features, runs 2-layer MLP (16 hidden ReLU),
 * outputs argmax class (0 or 1) as one-byte records. C11, libc+libm only. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54414546) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], hidden = hd[2], C = hd[3];
    if (n_feat != 15 || hidden != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (2 * n_feat + (long)n_feat * hidden + hidden + (long)hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *h = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* ---- feature extraction (single pass over 64 bytes) ---- */
        float sum_x = 0, sum_x2 = 0;
        float sum_dx = 0, sum_dx2 = 0, max_dx = -1e9, min_dx = 1e9;
        int cnt_0 = 0, cnt_255 = 0, cnt_high = 0, cnt_low = 0;
        float ac1_num = 0, ac2_num = 0;
        int zc = 0;
        float sum_ddx = 0, sum_ddx2 = 0;

        float prev_x = xi[0];
        sum_x += prev_x; sum_x2 += prev_x * prev_x;
        if (prev_x == 0) cnt_0++; if (prev_x == 255) cnt_255++;
        if (prev_x > 200) cnt_high++; if (prev_x < 55) cnt_low++;

        float dx_prev = 0, dx_prev2 = 0; /* for autocorr and zero-cross */
        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            sum_x += cur; sum_x2 += cur * cur;
            if (cur == 0) cnt_0++; if (cur == 255) cnt_255++;
            if (cur > 200) cnt_high++; if (cur < 55) cnt_low++;

            float dx = cur - prev_x;
            sum_dx += dx; sum_dx2 += dx * dx;
            if (dx > max_dx) max_dx = dx;
            if (dx < min_dx) min_dx = dx;

            if (j >= 2) { /* have dx_prev2, dx_prev, dx */
                ac2_num += dx_prev2 * dx;
                if (dx_prev2 * dx_prev < 0) zc++;
            }
            if (j >= 1) { /* have dx_prev, dx */
                ac1_num += dx_prev * dx;
            }

            /* second difference: ddx = dx - dx_prev */
            if (j >= 1) {
                float ddx = dx - dx_prev;
                sum_ddx += ddx; sum_ddx2 += ddx * ddx;
            }

            dx_prev2 = dx_prev;
            dx_prev = dx;
            prev_x = cur;
        }
        /* last zero-crossing check for dx[61]*dx[62] already done in loop when j=63? */
        /* loop j=1..63: when j=63, dx_prev=dx[62], dx=dx[63] -> ac1_num += dx[62]*dx[63] */
        /* zero-cross: at j=63, dx_prev2=dx[61], dx_prev=dx[62] -> check dx[61]*dx[62] */
        /* so all 62 zero-crossings covered. */

        float mean_x = sum_x / 64.0f;
        float std_x = sqrtf(fmaxf(0.0f, sum_x2 / 64.0f - mean_x * mean_x));
        float mean_dx = sum_dx / 63.0f;
        float std_dx = sqrtf(fmaxf(0.0f, sum_dx2 / 63.0f - mean_dx * mean_dx));
        float denom = sum_dx2 + 1e-8f;
        float ac1 = ac1_num / denom;
        float ac2 = ac2_num / denom;
        float mean_ddx = sum_ddx / 62.0f;
        float std_ddx = sqrtf(fmaxf(0.0f, sum_ddx2 / 62.0f - mean_ddx * mean_ddx));

        feat[0] = mean_x; feat[1] = std_x;
        feat[2] = mean_dx; feat[3] = std_dx; feat[4] = max_dx; feat[5] = min_dx;
        feat[6] = (float)cnt_0; feat[7] = (float)cnt_255;
        feat[8] = (float)cnt_high; feat[9] = (float)cnt_low;
        feat[10] = ac1; feat[11] = ac2;
        feat[12] = (float)zc;
        feat[13] = mean_ddx; feat[14] = std_ddx;

        /* ---- standardize ---- */
        for (int f = 0; f < n_feat; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        /* ---- MLP forward: h = ReLU(feat @ W1 + b1), logits = h @ W2 + b2 ---- */
        for (int u = 0; u < hidden; u++) {
            float acc = b1[u];
            for (int f = 0; f < n_feat; f++) acc += feat[f] * W1[(long)f * hidden + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < hidden; u++) acc += h[u] * W2[(long)u * C + c];
            logits[c] = acc;
        }

        /* ---- argmax ---- */
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```