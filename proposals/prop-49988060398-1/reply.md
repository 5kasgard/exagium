```hypothesis
Family: label-diffrelu. The task is anomaly detection on 64-sample quantized sinusoids; anomalies are local (spike, level shift, frequency change). A linear model on raw bytes misses temporal structure. This family computes per-position z-scores, then first differences and their positive/negative parts (ReLU), yielding 188 features (64 z, 62 pos-diff, 62 neg-diff). A linear classifier on these features captures local deviations while remaining extremely fast at inference (only table lookups, subtractions, ReLU, and a dot product). If dev accuracy does not exceed label-linear by >0.5%, the feature expansion is not justified.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed architecture
NUM_FEATURES = 188  # 64 z + 62 pos_diff + 62 neg_diff
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Compute per-position z-score tables on ALL training data
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    # Precompute z-table for each position and byte value
    z_table = ((np.arange(256, dtype=np.float64) - mu[:, None]) / sd[:, None]).astype(np.float32)  # (d, 256)

    # Transform training data to features
    def make_features(X_bytes):
        n = X_bytes.shape[0]
        z = np.empty((n, d), dtype=np.float32)
        for j in range(d):
            z[:, j] = z_table[j, X_bytes[:, j]]
        # differences
        diff = z[:, 1:] - z[:, :-1]  # (n, 63)
        pos = np.maximum(diff, 0)
        neg = np.maximum(-diff, 0)
        # concatenate
        feats = np.concatenate([z, pos, neg], axis=1)  # (n, 188)
        return feats

    Z = make_features(X)
    n, k = Z.shape
    assert k == NUM_FEATURES

    # Initialize weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, num_features, C; z_table[d][256]; W[num_features][C]; b[C]
    magic = 0x44494652  # 'DIFR'
    out = struct.pack("<4i", magic, d, NUM_FEATURES, C)
    out += z_table.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diffrelu inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x44494652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_features = hd[2], C = hd[3];
    if (d != 64 || num_features != 188 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)num_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *z_table = (const float *)(hd + 4);
    const float *W = z_table + (long)d * 256;
    const float *b = W + (long)num_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *feats = malloc(sizeof(float) * num_features);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-scored values
        for (int j = 0; j < d; j++) {
            z[j] = z_table[(long)j * 256 + xi[j]];
        }
        // features: z (64), pos_diff (62), neg_diff (62)
        memcpy(feats, z, sizeof(float) * d);
        for (int j = 0; j < d - 2; j++) {  // 0..61 for 62 diffs
            float diff = z[j + 1] - z[j];
            feats[d + j] = diff > 0.0f ? diff : 0.0f;
            feats[d + 62 + j] = diff < 0.0f ? -diff : 0.0f;
        }
        // linear scores
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < num_features; f++) {
            float val = feats[f];
            scores[0] += val * W[(long)f * C + 0];
            scores[1] += val * W[(long)f * C + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```