```hypothesis
Family: anofeat2 (anomaly features v2). The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) create distinct signatures in temporal derivatives and local statistics. A small set of 16 handcrafted features (means, ranges, max/mean abs 1st/2nd differences, zero-crossings, autocorr) captures these signatures with near-zero inference cost. A tiny 1-hidden-layer MLP (16 ReLU units) on these features should exceed label-linear accuracy (which uses 64×256 lookup tables) at a fraction of the CPU cost. Failure mode: if features are insufficiently discriminative, accuracy will stall near 0.96.
```
```python
"""anofeat2: anomaly detection via 16 temporal features + tiny MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x414E4F46, d, F, H, C; float32 feat_mean[F], feat_std[F],
W1[F*H], b1[H], W2[H*C], b2[C] (H=16, F=16, C=2)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 16  # hidden units
F = 16  # number of features

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)

    # 1: mean, 2: std
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1) + 1e-6

    # 3: mean first half, 4: mean second half
    feats[:, 2] = x[:, :32].mean(axis=1)
    feats[:, 3] = x[:, 32:].mean(axis=1)

    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]

    # 5: max abs d1, 6: max abs d2
    feats[:, 4] = np.abs(d1).max(axis=1)
    feats[:, 5] = np.abs(d2).max(axis=1)

    # 7: mean abs d1, 8: mean abs d2
    feats[:, 6] = np.abs(d1).mean(axis=1)
    feats[:, 7] = np.abs(d2).mean(axis=1)

    # 9: zero crossings d1, 10: zero crossings d2
    feats[:, 8] = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)
    feats[:, 9] = ((d2[:, 1:] * d2[:, :-1]) < 0).sum(axis=1)

    # 11: d1[0], 12: d1[31], 13: d1[62]
    feats[:, 10] = d1[:, 0]
    feats[:, 11] = d1[:, 31]
    feats[:, 12] = d1[:, -1]

    # 14: autocorr lag 1 (normalized)
    xc = x - x.mean(axis=1, keepdims=True)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-6
    feats[:, 13] = num / den

    # 15: range first half, 16: range second half
    feats[:, 14] = x[:, :32].max(axis=1) - x[:, :32].min(axis=1)
    feats[:, 15] = x[:, 32:].max(axis=1) - x[:, 32:].min(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    Z = extract_features(X)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32) + 1e-6
    Z = (Z - feat_mean) / feat_std

    # Init MLP
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x414E4F46  # 'ANOF'
    out = struct.pack("<5i", magic, 64, F, H, C)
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
/* anofeat2 inference: ./infer weights.bin in.rec N
 * 16 temporal features + 1-hidden-layer MLP (16 ReLU, 2 out). */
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
    if (nw < 20 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 16 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (F * 2 + F * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], h[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 1: mean, 2: std
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f) + 1e-6f;
        feat[0] = mean; feat[1] = std;

        // 3: mean first half, 4: mean second half
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 32; j++) sum1 += xf[j];
        for (int j = 32; j < 64; j++) sum2 += xf[j];
        feat[2] = sum1 / 32.0f; feat[3] = sum2 / 32.0f;

        // First differences d1[63], second differences d2[62]
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        // 5: max abs d1, 6: max abs d2
        float max_ad1 = 0.0f, max_ad2 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max_ad1) max_ad1 = a; }
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max_ad2) max_ad2 = a; }
        feat[4] = max_ad1; feat[5] = max_ad2;

        // 7: mean abs d1, 8: mean abs d2
        float sum_ad1 = 0.0f, sum_ad2 = 0.0f;
        for (int j = 0; j < 63; j++) sum_ad1 += fabsf(d1[j]);
        for (int j = 0; j < 62; j++) sum_ad2 += fabsf(d2[j]);
        feat[6] = sum_ad1 / 63.0f; feat[7] = sum_ad2 / 62.0f;

        // 9: zero crossings d1, 10: zero crossings d2
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc1++;
        for (int j = 0; j < 61; j++) if (d2[j] * d2[j+1] < 0.0f) zc2++;
        feat[8] = (float)zc1; feat[9] = (float)zc2;

        // 11: d1[0], 12: d1[31], 13: d1[62]
        feat[10] = d1[0]; feat[11] = d1[31]; feat[12] = d1[62];

        // 14: autocorr lag 1
        float xc[64], num = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) { xc[j] = xf[j] - mean; den += xc[j] * xc[j]; }
        for (int j = 0; j < 63; j++) num += xc[j] * xc[j+1];
        feat[13] = num / (den + 1e-6f);

        // 15: range first half, 16: range second half
        float min1 = xf[0], max1 = xf[0], min2 = xf[32], max2 = xf[32];
        for (int j = 1; j < 32; j++) { if (xf[j] < min1) min1 = xf[j]; if (xf[j] > max1) max1 = xf[j]; }
        for (int j = 33; j < 64; j++) { if (xf[j] < min2) min2 = xf[j]; if (xf[j] > max2) max2 = xf[j]; }
        feat[14] = max1 - min1; feat[15] = max2 - min2;

        // Standardize features
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // MLP forward: h = ReLU(feat @ W1 + b1)
        for (int u = 0; u < 16; u++) {
            float acc = b1[u];
            for (int j = 0; j < 16; j++) acc += feat[j] * W1[(long)j * 16 + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        // logits = h @ W2 + b2
        logits[0] = b2[0]; logits[1] = b2[1];
        for (int u = 0; u < 16; u++) {
            logits[0] += h[u] * W2[(long)u * 2 + 0];
            logits[1] += h[u] * W2[(long)u * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```