```hypothesis
Family: tsmlp (Time Series MLP). Handcrafted features (mean, diff stats, autocorr, zero-crossings) directly target the three anomaly types (spike, level shift, freq change) in 64-sample sinusoids. A 16→16→2 MLP on 16 normalized features has ~1.4KB weights vs 64KB for label-linear, so inference is ~10x faster. If dev accuracy ≤ label-linear, the feature set is insufficient.
```
```python
"""tsmlp: Time-series feature MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts 16 statistical features per 64-sample window, normalizes, trains 16→16→2 MLP.
Exports: magic 0x54534D4C, nfeat, nhid, nclass; float32 mean[16], std[16], W1[16,16], b1[16], W2[16,2], b2[2]."""
import json, math, struct, sys

import numpy as np

NFEAT, NHID, NCLASS = 16, 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte*8/255 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, NFEAT), np.float32)
    X = dequantize(X_bytes)  # (n, 64) float32
    for i in range(n):
        x = X[i]
        mu = x.mean()
        xc = x - mu
        var = (xc * xc).mean()
        std = math.sqrt(var) if var > 0 else 1.0
        # 1: mean
        feats[i, 0] = mu
        # 2: std
        feats[i, 1] = std
        # diffs
        d1 = x[1:] - x[:-1]  # 63
        ad1 = np.abs(d1)
        # 3: max abs first diff
        feats[i, 2] = ad1.max()
        # 4: mean abs first diff
        feats[i, 3] = ad1.mean()
        # second diff
        d2 = x[2:] - 2 * x[1:-1] + x[:-2]  # 62
        ad2 = np.abs(d2)
        # 5: max abs second diff
        feats[i, 4] = ad2.max()
        # 6: zero crossing rate of xc
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i, 5] = zc / 63.0
        # autocorrelations
        xc_norm = xc / (std * 64)  # scale for numerical stability
        for lag, idx in [(1, 6), (2, 7), (3, 8), (4, 9)]:
            if lag < 64:
                ac = (xc[:-lag] * xc[lag:]).sum() / (64 * var) if var > 0 else 0.0
                feats[i, idx] = ac
        # 11: energy (mean square)
        feats[i, 10] = (x * x).mean()
        # 12: mean abs
        feats[i, 11] = np.abs(x).mean()
        # 13: max
        feats[i, 12] = x.max()
        # 14: min
        feats[i, 13] = x.min()
        # 15: skewness
        if var > 0:
            feats[i, 14] = ((xc ** 3).mean()) / (std ** 3)
        else:
            feats[i, 14] = 0.0
        # 16: kurtosis (excess)
        if var > 0:
            feats[i, 15] = ((xc ** 4).mean()) / (var * var) - 3.0
        else:
            feats[i, 15] = 0.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["classes"] == NCLASS
    assert card["input"]["bytes"] == 64

    # Extract features
    Z = extract_features(X_bytes)  # (n, 16)
    n = Z.shape[0]

    # Normalize features using training statistics
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std < 1e-6] = 1.0
    Z_norm = ((Z - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # MLP: 16 -> 16 (ReLU) -> 2
    W1 = (rng.uniform(-1, 1, (NFEAT, NHID)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b1 = np.zeros(NHID, np.float32)
    W2 = (rng.uniform(-1, 1, (NHID, NCLASS)) * math.sqrt(6.0 / NHID)).astype(np.float32)
    b2 = np.zeros(NCLASS, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            # Forward
            h_pre = z @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            # Backward
            g = softmax_grad(logits, yy)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[h_pre <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, nfeat, nhid, nclass
    out = struct.pack("<4i", 0x54534D4C, NFEAT, NHID, NCLASS)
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
/* tsmlp infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x54534D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nhid = hd[2], nclass = hd[3];
    if (nfeat != 16 || nhid != 16 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (nfeat * 2 + nfeat * nhid + nhid + nhid * nclass + nclass);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += nfeat;
    const float *f_std = p; p += nfeat;
    const float *W1 = p; p += nfeat * nhid;
    const float *b1 = p; p += nhid;
    const float *W2 = p; p += nhid * nclass;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *hidden = malloc(sizeof(float) * nhid);
    float *logits = malloc(sizeof(float) * nclass);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize and compute features in one pass
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // Mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xs[j];
        float mu = sum / 64.0f;

        // Variance, mean abs, max, min, energy
        float var = 0.0f, mean_abs = 0.0f, energy = 0.0f;
        float xmax = xs[0], xmin = xs[0];
        for (int j = 0; j < 64; j++) {
            float xc = xs[j] - mu;
            var += xc * xc;
            mean_abs += fabsf(xc);
            energy += xs[j] * xs[j];
            if (xs[j] > xmax) xmax = xs[j];
            if (xs[j] < xmin) xmin = xs[j];
        }
        var /= 64.0f;
        float std = sqrtf(var > 0 ? var : 1.0f);
        mean_abs /= 64.0f;
        energy /= 64.0f;

        // Diffs
        float max_ad1 = 0.0f, sum_ad1 = 0.0f;
        float max_ad2 = 0.0f;
        int zc = 0;
        float xc_prev = xs[0] - mu;
        float xc_prev2 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float xc = xs[j] - mu;
            float d1 = xc - xc_prev;
            float ad1 = fabsf(d1);
            if (ad1 > max_ad1) max_ad1 = ad1;
            sum_ad1 += ad1;
            if (j >= 2) {
                float d2 = xc - 2 * xc_prev + xc_prev2;
                float ad2 = fabsf(d2);
                if (ad2 > max_ad2) max_ad2 = ad2;
            }
            if (xc_prev * xc < 0) zc++;
            xc_prev2 = xc_prev;
            xc_prev = xc;
        }
        float mean_ad1 = sum_ad1 / 63.0f;
        float zcr = zc / 63.0f;

        // Autocorrelations
        float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f, ac4 = 0.0f;
        if (var > 0) {
            for (int j = 0; j < 63; j++) ac1 += (xs[j] - mu) * (xs[j + 1] - mu);
            for (int j = 0; j < 62; j++) ac2 += (xs[j] - mu) * (xs[j + 2] - mu);
            for (int j = 0; j < 61; j++) ac3 += (xs[j] - mu) * (xs[j + 3] - mu);
            for (int j = 0; j < 60; j++) ac4 += (xs[j] - mu) * (xs[j + 4] - mu);
            float denom = 64.0f * var;
            ac1 /= denom; ac2 /= denom; ac3 /= denom; ac4 /= denom;
        }

        // Skewness, kurtosis
        float skew = 0.0f, kurt = 0.0f;
        if (var > 0) {
            float m3 = 0.0f, m4 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float xc = xs[j] - mu;
                float xc2 = xc * xc;
                m3 += xc2 * xc;
                m4 += xc2 * xc2;
            }
            m3 /= 64.0f; m4 /= 64.0f;
            skew = m3 / (std * var);
            kurt = m4 / (var * var) - 3.0f;
        }

        // Pack features
        feat[0] = mu;
        feat[1] = std;
        feat[2] = max_ad1;
        feat[3] = mean_ad1;
        feat[4] = max_ad2;
        feat[5] = zcr;
        feat[6] = ac1;
        feat[7] = ac2;
        feat[8] = ac3;
        feat[9] = ac4;
        feat[10] = energy;
        feat[11] = mean_abs;
        feat[12] = xmax;
        feat[13] = xmin;
        feat[14] = skew;
        feat[15] = kurt;

        // Normalize
        for (int j = 0; j < nfeat; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        // Hidden layer: ReLU(W1^T * feat + b1)
        for (int h = 0; h < nhid; h++) {
            float acc = b1[h];
            for (int j = 0; j < nfeat; j++) acc += feat[j] * W1[j * nhid + h];
            hidden[h] = acc > 0 ? acc : 0;
        }

        // Output layer
        for (int c = 0; c < nclass; c++) {
            float acc = b2[c];
            for (int h = 0; h < nhid; h++) acc += hidden[h] * W2[h * nclass + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < nclass; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```