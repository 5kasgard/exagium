```hypothesis
Family: feat-mlp2 (handcrafted time-series features + 2-layer MLP).
Why: The three anomaly types (spike, level shift, frequency change) produce distinct signatures in simple statistics (max diff, zero-crossings, autocorrelation, energy ratios). A small MLP on 20 such features captures non-linear interactions with very low inference cost (≈1500 multiply-adds). This should beat label-linear (0.9695) and approach the 0.9880 frontier.
Failure: If dev accuracy < 0.97 or inference cost > 5000 instructions/item, the feature set is insufficient or the MLP is too large.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 100
HIDDEN = 64
MAGIC = 0x464D4C32  # FML2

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
    feats = np.zeros((n, 20), np.float32)
    for i in range(n):
        s = x[i]
        # 1 mean, 2 std, 3 min, 4 max
        mu = s.mean()
        sd = s.std()
        feats[i, 0] = mu
        feats[i, 1] = sd if sd > 0 else 1.0
        feats[i, 2] = s.min()
        feats[i, 3] = s.max()
        # differences
        d1 = s[1:] - s[:-1]                 # 63
        d2 = d1[1:] - d1[:-1]               # 62
        ad1 = np.abs(d1)
        ad2 = np.abs(d2)
        feats[i, 4] = ad1.mean()
        feats[i, 5] = ad1.max()
        feats[i, 6] = ad2.mean()
        feats[i, 7] = ad2.max()
        # zero crossings
        zc_s = ((s[:-1] - mu) * (s[1:] - mu) < 0).sum()
        zc_d = (d1[:-1] * d1[1:] < 0).sum()
        feats[i, 8] = zc_s
        feats[i, 9] = zc_d
        # autocorrelation lags 1-4
        var = sd * sd
        for lag in range(1, 5):
            if var > 0:
                feats[i, 9 + lag] = np.corrcoef(s[:-lag], s[lag:])[0, 1]
            else:
                feats[i, 9 + lag] = 0.0
        # ratio of diff1 power to variance
        feats[i, 14] = (ad1 * ad1).sum() / (var * 63) if var > 0 else 0.0
        # peak count and average distance
        peaks = ((s[1:-1] > s[:-2]) & (s[1:-1] > s[2:])).nonzero()[0]
        pc = len(peaks)
        feats[i, 15] = pc
        feats[i, 16] = (peaks[-1] - peaks[0]) / (pc - 1) if pc > 1 else 64.0
        # skewness, kurtosis
        if sd > 0:
            z = (s - mu) / sd
            feats[i, 17] = (z**3).mean()
            feats[i, 18] = (z**4).mean() - 3.0
        else:
            feats[i, 17] = 0.0
            feats[i, 18] = -3.0
        # energy ratio first half / second half
        e1 = (s[:32]**2).sum()
        e2 = (s[32:]**2).sum()
        feats[i, 19] = e1 / e2 if e2 > 0 else 1.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # features
    Z = compute_features(X)  # (n, 20)
    k = Z.shape[1]

    # split last 20% for validation (not used for training, but we could early stop; we just train on all)
    rng = np.random.default_rng(SEED)
    # initialize MLP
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
    for _ in range(EPOCHS):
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
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0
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

    # pack weights
    out = struct.pack("<4i", MAGIC, k, HIDDEN, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

static void compute_features(const unsigned char *s, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)s[i];
    // 1 mean, 2 std, 3 min, 4 max
    float mu = 0.0f;
    for (int i = 0; i < 64; i++) mu += x[i];
    mu /= 64.0f;
    float var = 0.0f, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mu;
        var += d * d;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    var /= 64.0f;
    float sd = sqrtf(var);
    feat[0] = mu;
    feat[1] = sd > 0 ? sd : 1.0f;
    feat[2] = mn;
    feat[3] = mx;
    // differences
    float d1[63], d2[62];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mad1 = 0.0f, mxd1 = 0.0f, mad2 = 0.0f, mxd2 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float a = fabsf(d1[i]);
        mad1 += a;
        if (a > mxd1) mxd1 = a;
    }
    for (int i = 0; i < 62; i++) {
        float a = fabsf(d2[i]);
        mad2 += a;
        if (a > mxd2) mxd2 = a;
    }
    feat[4] = mad1 / 63.0f;
    feat[5] = mxd1;
    feat[6] = mad2 / 62.0f;
    feat[7] = mxd2;
    // zero crossings
    int zc_s = 0, zc_d = 0;
    for (int i = 0; i < 63; i++) {
        if ((x[i] - mu) * (x[i+1] - mu) < 0) zc_s++;
        if (d1[i] * d1[i+1] < 0) zc_d++;
    }
    feat[8] = (float)zc_s;
    feat[9] = (float)zc_d;
    // autocorrelation lags 1-4
    for (int lag = 1; lag <= 4; lag++) {
        if (var > 0) {
            float cov = 0.0f;
            for (int i = 0; i < 64 - lag; i++) cov += (x[i] - mu) * (x[i+lag] - mu);
            cov /= (64 - lag);
            feat[9 + lag] = cov / var;
        } else {
            feat[9 + lag] = 0.0f;
        }
    }
    // ratio diff1 power to variance
    float pow_d1 = 0.0f;
    for (int i = 0; i < 63; i++) pow_d1 += d1[i] * d1[i];
    feat[14] = (var > 0) ? (pow_d1 / (var * 63.0f)) : 0.0f;
    // peak count and avg distance
    int peaks[64], pc = 0;
    for (int i = 1; i < 63; i++) if (x[i] > x[i-1] && x[i] > x[i+1]) peaks[pc++] = i;
    feat[15] = (float)pc;
    feat[16] = (pc > 1) ? ((float)(peaks[pc-1] - peaks[0]) / (pc - 1)) : 64.0f;
    // skewness, kurtosis
    if (sd > 0) {
        float skew = 0.0f, kurt = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mu) / sd;
            skew += z * z * z;
            kurt += z * z * z * z;
        }
        feat[17] = skew / 64.0f;
        feat[18] = kurt / 64.0f - 3.0f;
    } else {
        feat[17] = 0.0f;
        feat[18] = -3.0f;
    }
    // energy ratio first half / second half
    float e1 = 0.0f, e2 = 0.0f;
    for (int i = 0; i < 32; i++) e1 += x[i] * x[i];
    for (int i = 32; i < 64; i++) e2 += x[i] * x[i];
    feat[19] = (e2 > 0) ? (e1 / e2) : 1.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || nfeat != 20 || H != 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (nfeat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], hidden[64], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < nfeat; f++) sum += feat[f] * W1[f * H + h];
            hidden[h] = sum > 0 ? sum : 0.0f;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```