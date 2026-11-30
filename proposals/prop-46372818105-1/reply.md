```hypothesis
Family: label-spatial. Adds pairwise products of spatially adjacent pixels (4-connectivity + diagonals) to linear features, capturing local stroke structure critical for 8x8 digits. Should beat label-linear (0.9613) and approach label-mlp16 (0.9770) at similar inference cost (~3k ops/item). If dev accuracy ≤ label-linear, spatial crosses don't help this dataset.
```
```python
"""label-spatial: Linear classifier on spatially-augmented features (pixels + neighbor products).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports per-pixel and per-pair normalization + linear weights."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53504154  # 'SPAT' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_pairs(d=8):
    """Return list of (i,j) for 4-connected + diagonal neighbors in dxd grid, i<j."""
    pairs = []
    for r in range(d):
        for c in range(d):
            idx = r * d + c
            if c + 1 < d: pairs.append((idx, r * d + (c + 1)))           # right
            if r + 1 < d: pairs.append((idx, (r + 1) * d + c))           # down
            if r + 1 < d and c + 1 < d: pairs.append((idx, (r + 1) * d + (c + 1)))  # down-right
            if r + 1 < d and c - 1 >= 0: pairs.append((idx, (r + 1) * d + (c - 1)))  # down-left
    return pairs


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    pairs = build_pairs(8)
    n_pairs = len(pairs)  # 210
    n_feat = d + n_pairs  # 274

    rng = np.random.default_rng(SEED)

    # Compute features on training set for normalization
    Xf = X.astype(np.float32)
    # Pixel z-scores
    mu_px = Xf.mean(axis=0)
    sd_px = Xf.std(axis=0)
    sd_px[sd_px == 0] = 1.0
    Z = (Xf - mu_px) / sd_px

    # Pairwise products of normalized pixels
    P = np.empty((n, n_pairs), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        P[:, k] = Z[:, i] * Z[:, j]
    mu_pr = P.mean(axis=0)
    sd_pr = P.std(axis=0)
    sd_pr[sd_pr == 0] = 1.0
    Pn = (P - mu_pr) / sd_pr

    # Full feature matrix
    F = np.concatenate([Z, Pn], axis=1).astype(np.float32)  # (n, 274)

    # Train softmax regression with Adam
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]
            g = sg(f @ W + b, yy)
            grads = [f.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin
    # Header: magic, d, n_pairs, C
    # Then: mu_px[d], sd_px[d], pair_idx[n_pairs*2], mu_pr[n_pairs], sd_pr[n_pairs], W[n_feat*C], b[C]
    pair_idx = np.array(pairs, dtype=np.uint8).flatten()
    out = struct.pack("<4i", MAGIC, d, n_pairs, C)
    out += mu_px.astype("<f4").tobytes()
    out += sd_px.astype("<f4").tobytes()
    out += pair_idx.tobytes()
    out += mu_pr.astype("<f4").tobytes()
    out += sd_pr.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spatial infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic, d, n_pairs, C; mu_px[d], sd_px[d], pair_idx[n_pairs*2],
 * mu_pr[n_pairs], sd_pr[n_pairs], W[(d+n_pairs)*C], b[C] (all float32 except pair_idx uint8). */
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
    if (nw < 16 || hd[0] != 0x53504154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_pairs = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    int n_feat = d + n_pairs;
    size_t expected = 16
        + (size_t)d * 4 * 2           // mu_px, sd_px
        + (size_t)n_pairs * 2         // pair_idx (uint8)
        + (size_t)n_pairs * 4 * 2     // mu_pr, sd_pr
        + (size_t)n_feat * C * 4      // W
        + (size_t)C * 4;              // b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mu_px = (const float *)(hd + 4);
    const float *sd_px = mu_px + d;
    const uint8_t *pair_idx = (const uint8_t *)(sd_px + d);
    const float *mu_pr = (const float *)(pair_idx + n_pairs * 2);
    const float *sd_pr = mu_pr + n_pairs;
    const float *W = sd_pr + n_pairs;
    const float *b = W + (size_t)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * n_feat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Pixel z-scores
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu_px[j]) / sd_px[j];
        }
        // Copy to features
        memcpy(feat, z, d * sizeof(float));

        // Pairwise products
        for (int p = 0; p < n_pairs; p++) {
            int i1 = pair_idx[2*p];
            int i2 = pair_idx[2*p + 1];
            float prod = z[i1] * z[i2];
            feat[d + p] = (prod - mu_pr[p]) / sd_pr[p];
        }

        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float wf = feat[f];
            if (wf == 0.0f) continue;
            const float *wrow = W + (size_t)f * C;
            for (int c = 0; c < C; c++) scores[c] += wf * wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```