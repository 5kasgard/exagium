```hypothesis
Family: label-tempfeat (temporal features + linear). Anomalies (spikes, level shifts, frequency changes) manifest in derivatives and local statistics, not per-byte values alone. A linear model on 16 engineered features (mean, std, min, max, max|diff1|, max|diff2|, zero-crossings, lag-1/2 autocorr, 8 quantile bins of diff1) should capture these patterns with ~200 FLOPs/item. If dev accuracy doesn't exceed label-linear by ≥1.5%, the feature set is insufficient for this anomaly type.
```
```python
"""label-tempfeat: temporal features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16 per window): mean, std, min, max, max|diff1|, max|diff2|, zero-crossings(diff1),
autocorr lag1, lag2, and 8 quantile bins of diff1 (histogram). All z-scored per feature.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100, samples≤600k).
Exports: magic 0x54464531, n_feat=16, n_class=2; float32 feat_mean[16], feat_std[16], W[16][2], b[2]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54464531  # 'TEF1'
N_FEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, 16) float32"""
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first and second differences
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]         # (n, 62)
    # 4: max|d1|, 5: max|d2|
    f[:, 4] = np.abs(d1).max(axis=1)
    f[:, 5] = np.abs(d2).max(axis=1)
    # 6: zero crossings of d1
    f[:, 6] = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    # 7,8: autocorr lag 1, 2 of x (normalized)
    xc = x - x.mean(axis=1, keepdims=True)
    var = (xc * xc).mean(axis=1) + 1e-8
    f[:, 7] = (xc[:, 1:] * xc[:, :-1]).mean(axis=1) / var
    f[:, 8] = (xc[:, 2:] * xc[:, :-2]).mean(axis=1) / var
    # 9-16: 8 quantile bins of d1 (histogram over fixed edges)
    # edges at percentiles of training d1 distribution (approximate with fixed range)
    edges = np.linspace(-32, 32, 9, dtype=np.float32)  # 8 bins
    for i in range(n):
        hist, _ = np.histogram(d1[i], bins=edges, range=(-32, 32))
        f[i, 9:17] = hist.astype(np.float32)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    F = extract_features(X)  # (n, 16)
    n, d = F.shape
    assert d == N_FEAT

    # z-score features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    # logistic regression
    W = np.zeros((d, C), np.float32)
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
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, n_feat, n_class; feat_mean[16], feat_std[16], W[16][2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tempfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Output: 1-byte class (0/1).
 * Weights format: magic(0x54464531), n_feat=16, n_class=2;
 *   float32 feat_mean[16], feat_std[16], W[16][2], b[2]. */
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
    if (nw < 12 || hd[0] != 0x54464531) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * (16 + 16 + 16 * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + 16;
    const float *W         = feat_std + 16;
    const float *b         = W + 32;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean, 1: std, 2: min, 3: max
        float sum = 0.0f, minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            sum += xf[j];
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        float mean = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
        }
        float std = sqrtf(var / 64.0f);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

        // differences
        float d1[63], d2[62];
        float max_abs_d1 = 0.0f, max_abs_d2 = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            float ad = fabsf(d1[j]);
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            float ad = fabsf(d2[j]);
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        feat[4] = max_abs_d1; feat[5] = max_abs_d2;

        // zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        feat[6] = (float)zc;

        // autocorr lag 1, 2
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += (xf[j] - mean) * (xf[j+1] - mean);
        for (int j = 0; j < 62; j++) ac2 += (xf[j] - mean) * (xf[j+2] - mean);
        if (var > 0.0f) { ac1 /= var; ac2 /= var; }
        feat[7] = ac1; feat[8] = ac2;

        // 8 quantile bins of d1 (edges at -32,-24,-16,-8,0,8,16,24,32)
        int hist[8] = {0};
        for (int j = 0; j < 63; j++) {
            float v = d1[j];
            int bin;
            if (v < -28.0f) bin = 0;
            else if (v < -20.0f) bin = 1;
            else if (v < -12.0f) bin = 2;
            else if (v < -4.0f) bin = 3;
            else if (v < 4.0f) bin = 4;
            else if (v < 12.0f) bin = 5;
            else if (v < 20.0f) bin = 6;
            else if (v < 28.0f) bin = 7;
            else bin = 7;
            hist[bin]++;
        }
        for (int b = 0; b < 8; b++) feat[9 + b] = (float)hist[b];

        // standardize and classify
        for (int f = 0; f < 16; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 16; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```