```hypothesis
Family: anomfeat2 – handcrafted temporal features + tiny MLP.
Why: The anomalies (spike, level shift, frequency change) create distinct signatures in differences and autocorrelations that a linear model on raw bytes misses. A small MLP on 10 tailored features captures these non-linear interactions at very low inference cost (≈2k ops/item).
Failure signal: dev accuracy ≤ 0.97 (worse than featmlp) or instruction count > 10k/item.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (chosen on tuning split: last 20% of train.in)
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 10), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max |first diff|
    d1 = np.abs(np.diff(x, axis=1))
    f[:, 2] = d1.max(axis=1)
    # 3: max |second diff|
    d2 = np.abs(np.diff(d1, axis=1))
    f[:, 3] = d2.max(axis=1)
    # 4: total variation (sum |first diff|)
    f[:, 4] = d1.sum(axis=1)
    # 5: zero-crossing rate of first diff (sign changes)
    sgn = np.sign(np.diff(x, axis=1))
    f[:, 5] = (sgn[:, :-1] * sgn[:, 1:] < 0).sum(axis=1)
    # 6-8: autocorrelation at lag 1,2,3
    for lag in (1, 2, 3):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        num = (x1 * x2).sum(axis=1)
        den = np.sqrt((x1 * x1).sum(axis=1) * (x2 * x2).sum(axis=1)) + 1e-8
        f[:, 5 + lag] = num / den
    # 9: range (max-min)
    f[:, 9] = x.max(axis=1) - x.min(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Feature extraction
    F = compute_features(X)
    # Normalize features (z-score on training set)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # MLP: k -> H (ReLU) -> C
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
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
            h = np.maximum(z @ W1 + b1, 0)
            g = softmax_grad(h @ W2 + b2, yy)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, H, C, mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]
    magic = 0x414E4F46  # "ANOF"
    out = struct.pack("<4i", magic, k, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[16], scores[2];
    unsigned char rec[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        for (int j = 0; j < 64; j++) rec[j] = xi[j];

        // Feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += rec[j];
        feat[0] = sum / 64.0f;

        // Feature 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = rec[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        // First differences
        float d1[63];
        float max_d1 = 0.0f, tv = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = rec[j + 1] - rec[j];
            float ad = fabsf(diff);
            d1[j] = diff;
            if (ad > max_d1) max_d1 = ad;
            tv += ad;
        }
        feat[2] = max_d1;
        feat[4] = tv;

        // Second differences
        float max_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = fabsf(d1[j + 1] - d1[j]);
            if (d2 > max_d2) max_d2 = d2;
        }
        feat[3] = max_d2;

        // Feature 5: zero-crossing rate of first diff
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (d1[j] * d1[j + 1] < 0) zc++;
        }
        feat[5] = (float)zc;

        // Features 6-8: autocorrelation lag 1,2,3
        for (int lag = 1; lag <= 3; lag++) {
            float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
            for (int j = 0; j < 64 - lag; j++) {
                float a = rec[j], b = rec[j + lag];
                num += a * b;
                den1 += a * a;
                den2 += b * b;
            }
            feat[5 + lag] = num / (sqrtf(den1 * den2) + 1e-8f);
        }

        // Feature 9: range
        float mn = rec[0], mx = rec[0];
        for (int j = 1; j < 64; j++) {
            if (rec[j] < mn) mn = rec[j];
            if (rec[j] > mx) mx = rec[j];
        }
        feat[9] = mx - mn;

        // Normalize
        for (int j = 0; j < 10; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }

        // Hidden layer
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 10; j++) acc += feat[j] * W1[j * 16 + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[h * 2 + c];
            scores[c] = acc;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```