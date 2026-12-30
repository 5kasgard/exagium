```hypothesis
Family: stat-mlp (statistical features + tiny MLP). Anomalies (spike, level shift, freq change) create distinct signatures in robust statistics: spikes increase kurtosis and max|diff|, level shifts alter mean and autocorrelation, frequency changes affect zero-crossing rate and autocorr. A 11-feature vector (moments, diffs, zero-crossings, autocorr) fed to an 8-unit ReLU MLP captures non-linear interactions at ~2000 ops/item. This should beat label-linear (0.936) and approach feat-mlp (0.986) with lower cost. Failure: dev accuracy ≤ 0.94 or instructions > 5000.
```
```python
"""stat-mlp: statistical features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (11): mean, var, min, max, sum|diff1|, max|diff1|, sum|diff2|, max|diff2|,
zero-crossings(diff1), autocorr_lag1, kurtosis. Standardized, then MLP 11->8->2 (ReLU).
Exported: magic 0x53544D4C, n_feat, n_hid, n_cls; float32 mean[11], std[11], W1[11,8], b1[8], W2[8,2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, HIDDEN = 1, 3e-3, 1e-4, 64, 600000, 100, 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    x = X.astype(np.float32)
    # mean, var
    mean = x.mean(axis=1)
    m2 = (x * x).mean(axis=1)
    var = m2 - mean * mean
    # min, max
    minv = x.min(axis=1)
    maxv = x.max(axis=1)
    # diff1
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    ad1 = np.abs(diff1).sum(axis=1)
    mad1 = np.abs(diff1).max(axis=1)
    # diff2
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]  # (n, 62)
    ad2 = np.abs(diff2).sum(axis=1)
    mad2 = np.abs(diff2).max(axis=1)
    # zero crossings of diff1
    zc = ((diff1[:, :-1] * diff1[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    # autocorr lag 1
    xc = x - mean[:, None]
    ac_num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    ac_den = (xc * xc).sum(axis=1)
    ac = np.where(ac_den > 0, ac_num / ac_den, 0.0)
    # kurtosis (4th moment / std^4)
    std = np.sqrt(np.maximum(var, 1e-8))
    m4 = (xc ** 4).mean(axis=1)
    kurt = m4 / (std ** 4)
    # stack features
    feats = np.column_stack([mean, var, minv, maxv, ad1, mad1, ad2, mad2, zc, ac, kurt])
    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # features
    Z = compute_features(X)
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std
    k = Z.shape[1]

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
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
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    magic = 0x53544D4C  # 'STML'
    out = struct.pack("<4I", magic, k, HIDDEN, C)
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
/* stat-mlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Output: 1-byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_hid = hd[2], n_cls = hd[3];
    if (n_feat != 11 || n_hid != 8 || n_cls != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * (n_feat * 2 + n_feat * n_hid + n_hid + n_hid * n_cls + n_cls);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += n_feat;
    const float *f_std = ptr; ptr += n_feat;
    const float *W1 = ptr; ptr += n_feat * n_hid;
    const float *b1 = ptr; ptr += n_hid;
    const float *W2 = ptr; ptr += n_hid * n_cls;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], hid[8], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features on xi[64]
        float sum = 0, sum2 = 0;
        float minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;

        float ad1 = 0, mad1 = 0;
        float diff1[63];
        for (int j = 0; j < 63; j++) {
            float d = xi[j + 1] - xi[j];
            diff1[j] = d;
            float ad = fabsf(d);
            ad1 += ad;
            if (ad > mad1) mad1 = ad;
        }

        float ad2 = 0, mad2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = xi[j + 2] - 2 * xi[j + 1] + xi[j];
            float ad = fabsf(d);
            ad2 += ad;
            if (ad > mad2) mad2 = ad;
        }

        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (diff1[j] * diff1[j + 1] < 0) zc++;
        }

        float ac_num = 0, ac_den = 0;
        for (int j = 0; j < 63; j++) {
            float xc0 = xi[j] - mean;
            float xc1 = xi[j + 1] - mean;
            ac_num += xc0 * xc1;
            ac_den += xc0 * xc0;
        }
        float ac = (ac_den > 0) ? ac_num / ac_den : 0.0f;

        float m4 = 0;
        for (int j = 0; j < 64; j++) {
            float xc = xi[j] - mean;
            float xc2 = xc * xc;
            m4 += xc2 * xc2;
        }
        m4 /= 64.0f;
        float std = sqrtf(var > 1e-8f ? var : 1e-8f);
        float kurt = m4 / (std * std * std * std);

        // standardize
        feat[0] = (mean - f_mean[0]) / f_std[0];
        feat[1] = (var - f_mean[1]) / f_std[1];
        feat[2] = (minv - f_mean[2]) / f_std[2];
        feat[3] = (maxv - f_mean[3]) / f_std[3];
        feat[4] = (ad1 - f_mean[4]) / f_std[4];
        feat[5] = (mad1 - f_mean[5]) / f_std[5];
        feat[6] = (ad2 - f_mean[6]) / f_std[6];
        feat[7] = (mad2 - f_mean[7]) / f_std[7];
        feat[8] = (zc - f_mean[8]) / f_std[8];
        feat[9] = (ac - f_mean[9]) / f_std[9];
        feat[10] = (kurt - f_mean[10]) / f_std[10];

        // hidden layer
        for (int h = 0; h < n_hid; h++) {
            float sum = b1[h];
            for (int f = 0; f < n_feat; f++) sum += feat[f] * W1[f * n_hid + h];
            hid[h] = sum > 0 ? sum : 0;
        }

        // output layer
        for (int c = 0; c < n_cls; c++) {
            float sum = b2[c];
            for (int h = 0; h < n_hid; h++) sum += hid[h] * W2[h * n_cls + c];
            logits[c] = sum;
        }

        // argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```