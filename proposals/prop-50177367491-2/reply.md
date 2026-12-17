```hypothesis
Family: label-tsfeat (time-series features + logistic regression/MLP).
Why: Anomalies (spike, level shift, frequency change) in 64-sample sinusoids create distinct signatures in temporal derivatives and global statistics that per-position z-scoring misses. Explicit diff1/diff2/global features give the linear layer direct access to these patterns.
Failure: Dev accuracy ≤ label-linear, or inference instructions/item > 2× label-linear.
```
```python
"""label-tsfeat: time-series features (raw, diff1, diff2, global stats) + linear/MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54534631, d, H, C, F; float32 feat_mu[F], feat_sd[F];
then W1[F][W], b1[W]; if H: W2[H][C], b2[C] (W=H or C)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

MAGIC = 0x54534631  # 'TSF1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, F) float64 features."""
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float64)
    # raw (64)
    feats = [x]
    # diff1 (63)
    feats.append(x[:, 1:] - x[:, :-1])
    # diff2 (62)
    d1 = feats[-1]
    feats.append(d1[:, 1:] - d1[:, :-1])
    # global stats (4): mean, std, min, max of raw
    feats.append(x.mean(axis=1, keepdims=True))
    feats.append(x.std(axis=1, keepdims=True))
    feats.append(x.min(axis=1, keepdims=True))
    feats.append(x.max(axis=1, keepdims=True))
    Z = np.concatenate(feats, axis=1)
    return Z

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Feature extraction
    Z = extract_features(X)  # (n, F)
    n, F = Z.shape

    # Per-feature z-scoring stats
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    Z = Z.astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = H if H else C
    # Xavier init
    W1 = (rng.uniform(-1, 1, (F, W)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax grad
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0),
                         h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    # header: magic, d, H, C, F
    out = struct.pack("<5i", MAGIC, d, H, C, F)
    # feature stats: mu[F], sd[F] (float32)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    # model
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tsfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Features: raw(64), diff1(63), diff2(62), mean,std,min,max(4) = 193.
 * Z-scored with stored mu/sd, then linear/ReLU+linear. Output: argmax class (1 byte). */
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
    if (nw < 20 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    if (d != 64 || C < 1 || C > 256 || F != 193) { fprintf(stderr, "bad header dims\n"); return 3; }
    int W = H ? H : C;
    long expect = 20L + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0));
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // raw values as float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // features: raw (64)
        int fidx = 0;
        for (int j = 0; j < 64; j++) feat[fidx++] = xf[j];
        // diff1 (63)
        for (int j = 0; j < 63; j++) feat[fidx++] = xf[j+1] - xf[j];
        // diff2 (62)
        for (int j = 0; j < 62; j++) feat[fidx++] = (xf[j+2] - xf[j+1]) - (xf[j+1] - xf[j]);
        // global stats (4)
        float sum = 0, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) { sum += xf[j]; if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        float mean = sum / 64.0f;
        feat[fidx++] = mean;
        float var = 0; for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d*d; }
        feat[fidx++] = sqrtf(var / 64.0f);
        feat[fidx++] = minv;
        feat[fidx++] = maxv;

        // z-score
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        // first layer
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < F; j++) {
            float v = feat[j];
            const float *wrow = W1 + (long)j * W;
            for (int w = 0; w < W; w++) acc[w] += v * wrow[w];
        }

        const float *logits = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                const float *wrow = W2 + (long)u * C;
                for (int c = 0; c < C; c++) sc[c] += h * wrow[c];
            }
            logits = sc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```