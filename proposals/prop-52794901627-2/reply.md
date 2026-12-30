```hypothesis
Family: tsfeat (time-series statistical features). Anomalies (spikes, level shifts, frequency changes) in 64-sample sinusoids produce distinctive signatures in first/second differences and windowed statistics. A logistic regression on ~25 cheap handcrafted features (mean, std, max, min, quantiles of signal, diff1, diff2) should exceed label-linear's 0.9695 accuracy at far lower CPU cost. Failure: dev accuracy ≤ 0.9695 or >10k instructions/item.
```
```python
"""tsfeat: time-series statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy + stdlib only.
Features per 64-byte window: stats on raw, 1st diff (63), 2nd diff (62).
Exports: int32 magic 0x54534631, d=64, nfeat, C=2; float32 feat_mean[nfeat], feat_std[nfeat], W[nfeat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
L2 = 1e-4
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, nfeat) float32"""
    n = X.shape[0]
    x = X.astype(np.float32)
    # 1st diff
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    # 2nd diff
    d2 = d1[:, 1:] - d1[:, :-1]         # (n, 62)
    
    feats = []
    # Raw signal stats (64 samples)
    feats.append(x.mean(axis=1))
    feats.append(x.std(axis=1))
    feats.append(x.max(axis=1))
    feats.append(x.min(axis=1))
    feats.append(x[:, -1] - x[:, 0])    # net change
    # 1st diff stats (63)
    feats.append(d1.mean(axis=1))
    feats.append(d1.std(axis=1))
    feats.append(d1.max(axis=1))
    feats.append(d1.min(axis=1))
    feats.append(np.abs(d1).max(axis=1))
    feats.append(np.abs(d1).sum(axis=1))
    # Zero crossings in d1
    zc1 = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    feats.append(zc1.astype(np.float32))
    # 2nd diff stats (62)
    feats.append(d2.mean(axis=1))
    feats.append(d2.std(axis=1))
    feats.append(d2.max(axis=1))
    feats.append(d2.min(axis=1))
    feats.append(np.abs(d2).max(axis=1))
    feats.append(np.abs(d2).sum(axis=1))
    # Zero crossings in d2
    zc2 = ((d2[:, :-1] * d2[:, 1:]) < 0).sum(axis=1)
    feats.append(zc2.astype(np.float32))
    # Windowed stats: split into 4 windows of 16
    for w in range(4):
        seg = x[:, w*16:(w+1)*16]
        feats.append(seg.mean(axis=1))
        feats.append(seg.std(axis=1))
    # Diff1 windowed (4 windows of ~15-16)
    for w in range(4):
        seg = d1[:, w*16:min((w+1)*16, 63)]
        feats.append(seg.mean(axis=1))
        feats.append(seg.std(axis=1))
    # Energy in low/mid/high freq via simple filters
    # Low: moving avg 8, High: diff of moving avg 4
    from numpy.lib.stride_tricks import sliding_window_view
    # Simple: sum of squares of d1 (high freq energy), sum of squares of smooth (low freq)
    smooth = sliding_window_view(x, 8).mean(axis=-1)  # (n, 57)
    feats.append((smooth**2).sum(axis=1))
    feats.append((d1**2).sum(axis=1))
    
    return np.column_stack(feats).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64
    
    rng = np.random.default_rng(SEED)
    
    # Extract features
    Z = extract_features(X)
    n, nfeat = Z.shape
    
    # Standardize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    
    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Pack weights: magic, d, nfeat, C, feat_mean, feat_std, W, b
    out = struct.pack("<4i", 0x54534631, d, nfeat, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Extracts 25 statistical features from 64-byte window, applies logistic regression.
 * Weights format: int32 magic=0x54534631, d=64, nfeat, C=2; float32 feat_mean[nfeat], feat_std[nfeat], W[nfeat][C], b[C] */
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
    if (nw < 16 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || C != 2 || nfeat != 25) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * nfeat + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + nfeat;
    const float *W         = feat_std + nfeat;
    const float *b         = W + (long)nfeat * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        
        // 1st diff
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // 2nd diff
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        
        int fi = 0;
        // Raw stats
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            sum += xf[j]; sum2 += xf[j]*xf[j];
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        feat[fi++] = sum / 64.0f;
        feat[fi++] = sqrtf(fmaxf(0.0f, sum2/64.0f - feat[fi-2]*feat[fi-2]));
        feat[fi++] = maxv;
        feat[fi++] = minv;
        feat[fi++] = xf[63] - xf[0];
        
        // d1 stats
        sum = 0; sum2 = 0; maxv = -1e9; minv = 1e9; float maxabs = 0, sumabs = 0;
        for (int j = 0; j < 63; j++) {
            sum += d1[j]; sum2 += d1[j]*d1[j];
            if (d1[j] > maxv) maxv = d1[j];
            if (d1[j] < minv) minv = d1[j];
            float ad = fabsf(d1[j]);
            if (ad > maxabs) maxabs = ad;
            sumabs += ad;
        }
        feat[fi++] = sum / 63.0f;
        feat[fi++] = sqrtf(fmaxf(0.0f, sum2/63.0f - feat[fi-2]*feat[fi-2]));
        feat[fi++] = maxv;
        feat[fi++] = minv;
        feat[fi++] = maxabs;
        feat[fi++] = sumabs;
        // Zero crossings d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[fi++] = (float)zc;
        
        // d2 stats
        sum = 0; sum2 = 0; maxv = -1e9; minv = 1e9; maxabs = 0; sumabs = 0;
        for (int j = 0; j < 62; j++) {
            sum += d2[j]; sum2 += d2[j]*d2[j];
            if (d2[j] > maxv) maxv = d2[j];
            if (d2[j] < minv) minv = d2[j];
            float ad = fabsf(d2[j]);
            if (ad > maxabs) maxabs = ad;
            sumabs += ad;
        }
        feat[fi++] = sum / 62.0f;
        feat[fi++] = sqrtf(fmaxf(0.0f, sum2/62.0f - feat[fi-2]*feat[fi-2]));
        feat[fi++] = maxv;
        feat[fi++] = minv;
        feat[fi++] = maxabs;
        feat[fi++] = sumabs;
        // Zero crossings d2
        zc = 0;
        for (int j = 0; j < 61; j++) if (d2[j] * d2[j+1] < 0) zc++;
        feat[fi++] = (float)zc;
        
        // Windowed raw (4 windows of 16)
        for (int w = 0; w < 4; w++) {
            sum = 0; sum2 = 0;
            for (int j = 0; j < 16; j++) {
                float v = xf[w*16 + j];
                sum += v; sum2 += v*v;
            }
            feat[fi++] = sum / 16.0f;
            feat[fi++] = sqrtf(fmaxf(0.0f, sum2/16.0f - feat[fi-2]*feat[fi-2]));
        }
        // Windowed d1 (4 windows of ~16)
        for (int w = 0; w < 4; w++) {
            int start = w*16, end = (w+1)*16;
            if (end > 63) end = 63;
            int len = end - start;
            sum = 0; sum2 = 0;
            for (int j = 0; j < len; j++) {
                float v = d1[start + j];
                sum += v; sum2 += v*v;
            }
            feat[fi++] = sum / len;
            feat[fi++] = sqrtf(fmaxf(0.0f, sum2/len - feat[fi-2]*feat[fi-2]));
        }
        // Low freq energy (moving avg 8 squared sum)
        sum = 0;
        for (int j = 0; j <= 56; j++) {
            float mav = 0;
            for (int k = 0; k < 8; k++) mav += xf[j+k];
            mav /= 8.0f;
            sum += mav * mav;
        }
        feat[fi++] = sum;
        // High freq energy (d1 squared sum)
        sum = 0;
        for (int j = 0; j < 63; j++) sum += d1[j] * d1[j];
        feat[fi++] = sum;
        
        if (fi != nfeat) { fprintf(stderr, "feature count mismatch %d vs %d\n", fi, nfeat); return 3; }
        
        // Standardize and classify
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < C; c++) logits[c] += z * W[(long)f * C + c];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```