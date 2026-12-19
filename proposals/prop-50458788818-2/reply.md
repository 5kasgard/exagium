```hypothesis
Family: label-anom (engineered features + tiny MLP). The anomalies are structured deviations in sinusoidal signals: spikes (local), level shifts (global mean), frequency changes (autocorrelation). Hand-crafted features (mean, std, diff stats, autocorrelations at lags 1,2,4,8,16, robust spike count) capture these invariants better than per-byte linear weights. A 2-layer MLP (16→32→2) on normalized features should beat label-linear on dev accuracy. If dev accuracy ≤ label-linear, the feature set is insufficient.
```
```python
"""label-anom: engineered features + 2-layer MLP for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic 0x414E4F4D ('ANOM'), nfeat=16, nhid=32, ncls=2
  float32 feat_mean[16], feat_std[16]
  float32 W1[16*32], b1[32], W2[32*2], b2[2]"""
import json, math, struct, sys
import numpy as np

SEED = 1
NHID = 32
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NFEAT = 16
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # inverse of (x+4)/8*255 approx
    feats = np.zeros((n, NFEAT), np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # 4: range
    feats[:, 4] = feats[:, 2] - feats[:, 3]
    # 5: mean abs first diff
    diff1 = np.diff(x, axis=1)
    feats[:, 5] = np.abs(diff1).mean(axis=1)
    # 6: max abs first diff
    feats[:, 6] = np.abs(diff1).max(axis=1)
    # 7: mean second diff
    diff2 = np.diff(diff1, axis=1)
    feats[:, 7] = diff2.mean(axis=1)
    # autocorrelations at lags 1,2,4,8,16
    for li, lag in enumerate([1, 2, 4, 8, 16]):
        if lag < d:
            x1 = x[:, :-lag]
            x2 = x[:, lag:]
            num = (x1 * x2).mean(axis=1)
            den = (x1 * x1).mean(axis=1) + 1e-6
            feats[:, 8 + li] = num / den
    # 13: skewness approx (mean((x-mean)^3)/std^3)
    xc = x - feats[:, 0:1]
    std = feats[:, 1:2] + 1e-6
    feats[:, 13] = ((xc**3).mean(axis=1) / (std**3)).flatten()
    # 14: kurtosis approx (mean((x-mean)^4)/std^4 - 3)
    feats[:, 14] = ((xc**4).mean(axis=1) / (std**4) - 3.0).flatten()
    # 15: spike fraction (|x-mean| > 2*std)
    feats[:, 15] = (np.abs(xc) > 2.0 * std).mean(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    F = compute_features(X)
    n, nfeat = F.shape
    assert nfeat == NFEAT

    # Normalize features on training set
    fmean = F.mean(axis=0).astype(np.float32)
    fstd = F.std(axis=0).astype(np.float32)
    fstd[fstd == 0] = 1.0
    Z = ((F - fmean) / fstd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Init weights
    W1 = (rng.uniform(-1, 1, (NFEAT, NHID)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b1 = np.zeros(NHID, np.float32)
    W2 = (rng.uniform(-1, 1, (NHID, C)) * math.sqrt(6.0 / NHID)).astype(np.float32)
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
            # forward
            h = z @ W1 + b1
            h = np.maximum(h, 0.0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T
            gh *= (h > 0)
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

    # Pack weights
    out = struct.pack("<4i", MAGIC, NFEAT, NHID, C)
    out += fmean.tobytes() + fstd.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-anom inference: engineered features + 2-layer ReLU MLP.
 * ./infer weights.bin in.rec N
 * Weights format: magic, nfeat, nhid, ncls; float32 feat_mean[nfeat], feat_std[nfeat],
 * W1[nfeat*nhid], b1[nhid], W2[nhid*ncls], b2[ncls] */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], nhid = hd[2], ncls = hd[3];
    if (nfeat != 16 || ncls != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2*nfeat + nfeat*nhid + nhid + nhid*ncls + ncls);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *ptr = (float *)(hd + 4);
    float *fmean = ptr; ptr += nfeat;
    float *fstd = ptr; ptr += nfeat;
    float *W1 = ptr; ptr += nfeat * nhid;
    float *b1 = ptr; ptr += nhid;
    float *W2 = ptr; ptr += nhid * ncls;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hid[32], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float [-4,4]
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = xi[j] / 255.0f * 8.0f - 4.0f;
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-6f);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;
        // first diff stats
        float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
        float prev = xi[0] / 255.0f * 8.0f - 4.0f;
        float diff1[63];
        for (int j = 1; j < 64; j++) {
            float v = xi[j] / 255.0f * 8.0f - 4.0f;
            float d = v - prev;
            diff1[j-1] = d;
            float ad = fabsf(d);
            sum_abs_diff1 += ad;
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            prev = v;
        }
        feat[5] = sum_abs_diff1 / 63.0f;
        feat[6] = max_abs_diff1;
        // second diff mean
        float sum_diff2 = 0.0f;
        for (int j = 1; j < 63; j++) sum_diff2 += diff1[j] - diff1[j-1];
        feat[7] = sum_diff2 / 62.0f;
        // autocorrelations
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        int lags[5] = {1,2,4,8,16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float num = 0.0f, den = 0.0f;
            for (int j = 0; j < 64 - lag; j++) {
                num += xf[j] * xf[j+lag];
                den += xf[j] * xf[j];
            }
            feat[8+li] = den > 0 ? num / den : 0.0f;
        }
        // skewness, kurtosis, spike fraction
        float m3 = 0.0f, m4 = 0.0f, spike = 0.0f;
        float thr = 2.0f * std;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            float d2 = d * d;
            float d3 = d2 * d;
            float d4 = d2 * d2;
            m3 += d3;
            m4 += d4;
            if (fabsf(d) > thr) spike += 1.0f;
        }
        feat[13] = m3 / 64.0f / (std*std*std + 1e-6f);
        feat[14] = m4 / 64.0f / (std*std*std*std + 1e-6f) - 3.0f;
        feat[15] = spike / 64.0f;
        // normalize
        for (int j = 0; j < nfeat; j++) feat[j] = (feat[j] - fmean[j]) / fstd[j];
        // hidden layer
        for (int h = 0; h < nhid; h++) {
            float acc = b1[h];
            for (int j = 0; j < nfeat; j++) acc += feat[j] * W1[j*nhid + h];
            hid[h] = acc > 0 ? acc : 0;
        }
        // output layer
        for (int c = 0; c < ncls; c++) {
            float acc = b2[c];
            for (int h = 0; h < nhid; h++) acc += hid[h] * W2[h*ncls + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```