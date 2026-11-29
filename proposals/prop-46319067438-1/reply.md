```hypothesis
Family: label-quantlinear. Learns per-pixel quantization thresholds (3 splits → 4 bins) on the tuning split to capture non-linear pixel responses (background/stroke/heavy), then trains a linear classifier on the 256 one-hot bin features. Optdigits pixels are ordinal 0–16 where fixed z-scoring (label-linear) cannot model saturation effects. Expects >0.965 accuracy at ~5500 Ir/item. Fails if dev accuracy ≤0.9613 or cost ≥6000 Ir/item.
```
```python
"""label-quantlinear: per-pixel learned quantization + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), stdlib+numpy only. Weights format:
  magic 0x514C4E54 ('QLNT'), int32 d, B, C; float32 thr[d][B-1], W[d*B][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
BINS = 4  # 3 thresholds per pixel


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def mutual_info(x_bin, y, C):
    """x_bin in 0..B-1, y in 0..C-1. Returns MI."""
    n = len(y)
    B = x_bin.max() + 1
    joint = np.zeros((B, C), dtype=np.int64)
    np.add.at(joint, (x_bin, y), 1)
    px = joint.sum(1) / n
    py = joint.sum(0) / n
    pxy = joint / n
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[None, :][nz] * py[:, None][nz]))))


def find_thresholds(x_col, y, C, B):
    """Brute-force best B-1 thresholds in 1..16 for a single pixel column (values 0..16)."""
    best_mi, best_thr = -1.0, None
    vals = np.arange(1, 17)  # possible split points between 0..16
    # For B=4, need 3 thresholds: C(16,3)=560 combos
    from itertools import combinations
    for combo in combinations(vals, B - 1):
        thr = np.array(combo, dtype=np.uint8)
        x_bin = np.searchsorted(thr, x_col, side='right')  # 0..B-1
        mi = mutual_info(x_bin, y, C)
        if mi > best_mi:
            best_mi, best_thr = mi, thr
    return best_thr


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Learn per-pixel thresholds on tuning set
    print("Learning quantization thresholds...", file=sys.stderr)
    thresholds = np.zeros((d, BINS - 1), dtype=np.uint8)
    for j in range(d):
        thresholds[j] = find_thresholds(X_tune[:, j], y_tune, C, BINS)

    # Quantize all training data
    def quantize(X_):
        Xq = np.zeros((X_.shape[0], d * BINS), dtype=np.float32)
        for j in range(d):
            bins = np.searchsorted(thresholds[j], X_[:, j], side='right')  # 0..BINS-1
            base = j * BINS
            Xq[np.arange(X_.shape[0]), base + bins] = 1.0
        return Xq

    Z = quantize(X_tr)
    k = Z.shape[1]  # d * BINS = 256

    # Linear model (same Adam as label-linear)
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
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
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

    # Pack weights: magic, d, B, C; thr[d][B-1]; W[d*B][C]; b[C]
    magic = 0x514C4E54  # 'QLNT'
    out = struct.pack("<4i", magic, d, BINS, C)
    out += thresholds.astype(np.float32).tobytes()  # store as float32 for C simplicity
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quantlinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: 1 byte class.
 * Weights: magic 0x514C4E54, int32 d,B,C; float32 thr[d][B-1], W[d*B][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x514C4E54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], B = hd[2], C = hd[3];
    if (d != 64 || B != 4 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * d * (B - 1) + 4L * d * B * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *thr = (const float *)(hd + 4);
    const float *W = thr + (long)d * (B - 1);
    const float *b = W + (long)d * B * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            /* find bin: thr[j][0..B-2] are thresholds */
            int bin = 0;
            const float *tj = thr + (long)j * (B - 1);
            if (v > tj[0]) bin++;
            if (v > tj[1]) bin++;
            if (v > tj[2]) bin++;
            /* add W[(j*B + bin)][c] */
            const float *wrow = W + (long)(j * B + bin) * C;
            for (int c = 0; c < C; c++) scores[c] += wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```