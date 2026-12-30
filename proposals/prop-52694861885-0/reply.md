```hypothesis
Family: label-anomstat (anomaly statistics + tiny MLP). The 64-byte windows are quantized noisy sinusoids; anomalies are large-magnitude (spike ±8σ, level shift +6σ) or structural (frequency change). Per-byte linear models cannot pool evidence across positions. Hand-crafted global statistics (max |Δ1|, max |Δ2|, half-window mean shift, outlier count, autocorr, zero-crossings) are position-invariant and directly target the three anomaly types. A 12→16→2 MLP on standardized features should reach >95% dev accuracy. If dev accuracy ≤ label-linear, the features are insufficient or quantization destroys signal.
```
```python
"""label-anomstat: anomaly detection via hand-crafted temporal statistics + tiny MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (12): mean, std, max, min, max|diff1|, max|diff2|, mean|diff1|, mean|diff2|,
|mean(first32)-mean(last32)|, outlier_count(|x-mean|>4*std), autocorr1, zero_crossing_rate.
Standardize features (mean 0, std 1 per feature on train). MLP: 12->16 ReLU -> 2 linear.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x414E4F4D, d=64, nfeat=12, H=16, C=2;
float32 feat_mean[12], feat_std[12], W1[12][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H, C = 16, 2
NFEAT = 12
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    Xf = X.astype(np.float32)
    for i in range(n):
        x = Xf[i]
        mu = x.mean()
        sd = x.std() + 1e-6
        d1 = x[1:] - x[:-1]          # 63
        d2 = x[2:] - 2*x[1:-1] + x[:-2]  # 62
        ad1 = np.abs(d1)
        ad2 = np.abs(d2)
        f[i, 0] = mu
        f[i, 1] = sd
        f[i, 2] = x.max()
        f[i, 3] = x.min()
        f[i, 4] = ad1.max()
        f[i, 5] = ad2.max()
        f[i, 6] = ad1.mean()
        f[i, 7] = ad2.mean()
        f[i, 8] = abs(x[:32].mean() - x[32:].mean())
        f[i, 9] = np.sum(np.abs(x - mu) > 4 * sd)
        # autocorr1
        xc = x - mu
        f[i, 10] = (xc[:-1] * xc[1:]).sum() / (xc * xc).sum()
        # zero crossing rate of d1
        f[i, 11] = np.sum(d1[:-1] * d1[1:] < 0) / 62.0
    return f

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    F = extract_features(X)
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NFEAT, H)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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

    out = struct.pack("<5i", MAGIC, 64, NFEAT, H, C)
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
/* label-anomstat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights layout (little-endian):
 *   int32 magic(0x414E4F4D), d=64, nfeat=12, H=16, C=2
 *   float32 feat_mean[12], feat_std[12]
 *   float32 W1[12][16], b1[16], W2[16][2], b2[2] */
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], NFEAT = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || NFEAT != 12 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (NFEAT * 2 + NFEAT * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std  = feat_mean + NFEAT;
    const float *W1 = feat_std + NFEAT;
    const float *b1 = W1 + NFEAT * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features on the fly
        float sum = 0, sum2 = 0;
        float xmax = -1e9, xmin = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v*v;
            if (v > xmax) xmax = v;
            if (v < xmin) xmin = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean*mean) + 1e-6f;

        float max_ad1 = 0, max_ad2 = 0, sum_ad1 = 0, sum_ad2 = 0;
        float zero_cross = 0;
        float autocorr_num = 0, autocorr_den = 0;
        float prev_d1 = 0;
        float sum_first = 0, sum_last = 0;

        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            float xc = v - mean;
            autocorr_den += xc * xc;
            if (j < 32) sum_first += v; else sum_last += v;
            if (j > 0) {
                float d1 = v - xi[j-1];
                float ad1 = fabsf(d1);
                sum_ad1 += ad1;
                if (ad1 > max_ad1) max_ad1 = ad1;
                if (j > 1) {
                    float d2 = v - 2*xi[j-1] + xi[j-2];
                    float ad2 = fabsf(d2);
                    sum_ad2 += ad2;
                    if (ad2 > max_ad2) max_ad2 = ad2;
                }
                if (j > 1) {
                    if (prev_d1 * d1 < 0) zero_cross += 1;
                }
                prev_d1 = d1;
                autocorr_num += (xi[j-1] - mean) * xc;
            }
        }
        float mean_ad1 = sum_ad1 / 63.0f;
        float mean_ad2 = sum_ad2 / 62.0f;
        float level_shift = fabsf(sum_first/32.0f - sum_last/32.0f);
        float outlier_cnt = 0;
        for (int j = 0; j < 64; j++) if (fabsf(xi[j] - mean) > 4 * std) outlier_cnt += 1;
        float autocorr1 = autocorr_num / autocorr_den;
        float zcr = zero_cross / 62.0f;

        float feats[12] = {
            mean, std, xmax, xmin,
            max_ad1, max_ad2, mean_ad1, mean_ad2,
            level_shift, outlier_cnt, autocorr1, zcr
        };

        // standardize
        for (int f = 0; f < NFEAT; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }

        // hidden layer
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int f = 0; f < NFEAT; f++) acc += feats[f] * W1[f * H + u];
            h[u] = acc > 0 ? acc : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[u * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```