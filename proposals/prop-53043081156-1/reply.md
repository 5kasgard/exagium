```hypothesis
Family: label-tslin (temporal-feature linear).  We engineer 201 features per 64-sample window: the raw signal (64), first differences (63), second differences (62), and 12 statistics (mean, std, max, min of each). A linear classifier on these features captures spikes (large 1st diff), level shifts (sustained 1st diff, large 2nd diff at edges), and frequency changes (altered 2nd diff pattern) better than raw bytes alone.  Inference cost stays low: ~201*2 multiply-adds per item.  If dev accuracy does not exceed label-linear's 0.9695 by ≥0.01, the feature set is insufficient for this task.
```
```python
"""label-tslin: linear model on engineered temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534C4E  # 'TSLN' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):  # X_bytes: (n, 64) uint8
    """Return (n, 201) float32 features."""
    # Convert to physical scale: byte = round((x+4)/8*255) -> x = byte/255*8 - 4
    x = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0  # (n,64)
    d1 = np.diff(x, axis=1)                 # (n,63)
    d2 = np.diff(d1, axis=1)                # (n,62)

    def stats(arr):
        return np.column_stack([
            arr.mean(axis=1), arr.std(axis=1), arr.max(axis=1), arr.min(axis=1)
        ])

    stat = np.concatenate([stats(x), stats(d1), stats(d2)], axis=1)  # (n,12)
    feats = np.concatenate([x, d1, d2, stat], axis=1).astype(np.float32)  # (n,201)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    Z = compute_features(X_bytes)  # (n, 201)
    n, k = Z.shape
    assert k == 201

    # Per-feature z-score on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    # Linear softmax: W (k, C), b (C)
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
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)  # (B, C)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, k, C, mu[k], sd[k], W[k*C], b[C] (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, k, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tslin inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wbuf;
    if (nw < 12 || hdr[0] != 0x54534C4E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hdr[1], C = hdr[2];
    if (k != 201 || C != 2) { fprintf(stderr, "bad dims: k=%d C=%d\n", k, C); return 3; }
    size_t expect = 12 + (size_t)k * 4 * 2 + (size_t)k * C * 4 + (size_t)C * 4;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expect); return 3; }

    const float *mu = (const float *)(wbuf + 12);
    const float *sd = mu + k;
    const float *W  = sd + k;
    const float *b  = W + (size_t)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * k);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, rec_len); return 3; }

        // Convert bytes to physical scale x = byte/255*8 - 4
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // First differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // Second differences
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        // Statistics
        float mean_x = 0, max_x = -1e9, min_x = 1e9;
        for (int j = 0; j < 64; j++) { mean_x += xf[j]; if (xf[j] > max_x) max_x = xf[j]; if (xf[j] < min_x) min_x = xf[j]; }
        mean_x /= 64.0f;
        float var_x = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean_x; var_x += d * d; }
        float std_x = sqrtf(var_x / 64.0f);

        float mean_d1 = 0, max_d1 = -1e9, min_d1 = 1e9;
        for (int j = 0; j < 63; j++) { mean_d1 += d1[j]; if (d1[j] > max_d1) max_d1 = d1[j]; if (d1[j] < min_d1) min_d1 = d1[j]; }
        mean_d1 /= 63.0f;
        float var_d1 = 0;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d * d; }
        float std_d1 = sqrtf(var_d1 / 63.0f);

        float mean_d2 = 0, max_d2 = -1e9, min_d2 = 1e9;
        for (int j = 0; j < 62; j++) { mean_d2 += d2[j]; if (d2[j] > max_d2) max_d2 = d2[j]; if (d2[j] < min_d2) min_d2 = d2[j]; }
        mean_d2 /= 62.0f;
        float var_d2 = 0;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var_d2 += d * d; }
        float std_d2 = sqrtf(var_d2 / 62.0f);

        // Assemble feature vector (201)
        int idx = 0;
        for (int j = 0; j < 64; j++) feat[idx++] = (xf[j] - mu[idx]) / sd[idx];
        for (int j = 0; j < 63; j++) feat[idx++] = (d1[j] - mu[idx]) / sd[idx];
        for (int j = 0; j < 62; j++) feat[idx++] = (d2[j] - mu[idx]) / sd[idx];
        feat[idx++] = (mean_x - mu[idx]) / sd[idx];
        feat[idx++] = (std_x - mu[idx]) / sd[idx];
        feat[idx++] = (max_x - mu[idx]) / sd[idx];
        feat[idx++] = (min_x - mu[idx]) / sd[idx];
        feat[idx++] = (mean_d1 - mu[idx]) / sd[idx];
        feat[idx++] = (std_d1 - mu[idx]) / sd[idx];
        feat[idx++] = (max_d1 - mu[idx]) / sd[idx];
        feat[idx++] = (min_d1 - mu[idx]) / sd[idx];
        feat[idx++] = (mean_d2 - mu[idx]) / sd[idx];
        feat[idx++] = (std_d2 - mu[idx]) / sd[idx];
        feat[idx++] = (max_d2 - mu[idx]) / sd[idx];
        feat[idx++] = (min_d2 - mu[idx]) / sd[idx];
        if (idx != k) { fprintf(stderr, "feature count mismatch %d vs %d\n", idx, k); return 3; }

        // Linear scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < k; f++) {
            float v = feat[f];
            for (int c = 0; c < C; c++) score[c] += v * W[(size_t)f * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```