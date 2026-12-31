```hypothesis
We propose a linear model on per-byte z-scored features augmented with four handcrafted global time-series features: mean, standard deviation, maximum absolute deviation, and lag-1 autocorrelation. These features are known to be effective for detecting spikes, level shifts, and frequency changes in noisy sinusoids. The model adds only a few dozen FLOPs per item at inference, keeping CPU cost low. If the global features do not improve over label-linear, the family will show no accuracy gain.
```

```python
"""tsfeat: linear model with per-byte z-scoring + global time-series features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread. Exports per-byte tables + global weights."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # TSF1
G = 4  # number of global features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def global_features(X):
    """X: (n, 64) uint8 -> returns (n, G) float32"""
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    feats = np.zeros((n, G), dtype=np.float32)
    # mean
    mean = Xf.mean(axis=1)
    feats[:, 0] = mean
    # std
    var = Xf.var(axis=1)
    std = np.sqrt(var + 1e-8)
    feats[:, 1] = std
    # max absolute deviation from mean
    dev = np.abs(Xf - mean[:, None])
    feats[:, 2] = dev.max(axis=1)
    # lag-1 autocorrelation
    # corr = sum((x_i - mean)*(x_{i+1} - mean)) / (63 * var)
    x0 = Xf[:, :-1] - mean[:, None]
    x1 = Xf[:, 1:] - mean[:, None]
    num = (x0 * x1).sum(axis=1)
    den = 63.0 * var + 1e-8
    feats[:, 3] = num / den
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-byte z-scoring (ordinal only, as per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    # build per-byte tables: for each position j, 256 values -> z-scored
    Zb = ((np.arange(256, dtype=np.float32) - mu[None, :]) / sd[None, :]).astype(np.float32)  # (256, d)

    # global features
    Gf = global_features(X)  # (n, G)
    # standardize global features on training set
    g_mu = Gf.mean(axis=0)
    g_sd = Gf.std(axis=0)
    g_sd[g_sd == 0] = 1.0
    Gf = (Gf - g_mu) / g_sd

    # concatenate features: per-byte (d) + global (G)
    # We will train on the concatenated feature vector of size d+G.
    # But we want to keep the per-byte lookup tables, so we train a linear model on:
    #   features = [Zb[x_0, 0], Zb[x_1, 1], ..., Zb[x_{d-1}, d-1], Gf_0, ..., Gf_{G-1}]
    # This is equivalent to a linear model on d+G features.
    # We can train by constructing the design matrix Z of shape (n, d+G).
    n = X.shape[0]
    Z = np.zeros((n, d + G), dtype=np.float32)
    for j in range(d):
        Z[:, j] = Zb[X[:, j], j]
    Z[:, d:] = Gf

    # linear model (logistic regression) with Adam
    W = (rng.uniform(-1, 1, (d + G, C)) * math.sqrt(6.0 / (d + G))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Extract per-byte tables: for each position j, table[byte] = W[j] * (byte - mu_j)/sd_j
    # W shape (d+G, C). First d rows correspond to per-byte features.
    W_byte = W[:d]  # (d, C)
    W_global = W[d:]  # (G, C)

    # Build T: (d, 256, C)
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        # Zb[:, j] is (256,)
        T[j] = (Zb[:, j, None] * W_byte[j][None, :]).astype(np.float32)  # (256, C)

    # Pack weights.bin
    # header: magic, d, H=0, C, G
    header = struct.pack("<5i", MAGIC, d, 0, C, G)
    # T: d * 256 * C floats
    # W_global: G * C floats
    # b: C floats
    # g_mu: G floats
    # g_sd: G floats
    out = header
    out += T.astype("<f4").tobytes()
    out += W_global.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += g_mu.astype("<f4").tobytes()
    out += g_sd.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], G = hd[4];
    if (C < 1 || C > 256 || H != 0 || d != 64 || G != 4) {
        fprintf(stderr, "bad weights config\n"); return 3;
    }
    /* expected size: header 20 bytes + T(d*256*C) + W_global(G*C) + b(C) + g_mu(G) + g_sd(G) */
    long expected = 20L + 4L * ((long)d * 256 * C + (long)G * C + C + G + G);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5); /* after 5 int32 */
    const float *T = p; p += (long)d * 256 * C;
    const float *W_global = p; p += (long)G * C;
    const float *bias = p; p += C;
    const float *g_mu = p; p += G;
    const float *g_sd = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *gfeat = malloc(sizeof(float) * G);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* per-byte tables */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }

        /* global features */
        float mean = 0.0f;
        for (int j = 0; j < d; j++) mean += xi[j];
        mean /= d;
        gfeat[0] = mean;

        float var = 0.0f;
        for (int j = 0; j < d; j++) {
            float diff = xi[j] - mean;
            var += diff * diff;
        }
        var /= d;
        float std = sqrtf(var + 1e-8f);
        gfeat[1] = std;

        float max_dev = 0.0f;
        for (int j = 0; j < d; j++) {
            float dev = fabsf(xi[j] - mean);
            if (dev > max_dev) max_dev = dev;
        }
        gfeat[2] = max_dev;

        float ac_num = 0.0f;
        for (int j = 0; j < d - 1; j++) {
            ac_num += (xi[j] - mean) * (xi[j + 1] - mean);
        }
        float ac_den = (d - 1) * var + 1e-8f;
        gfeat[3] = ac_num / ac_den;

        /* standardize and add global contribution */
        for (int g = 0; g < G; g++) {
            float val = (gfeat[g] - g_mu[g]) / g_sd[g];
            for (int c = 0; c < C; c++) {
                scores[c] += val * W_global[(long)g * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```