```hypothesis
Family: label-aug-linear (augmented linear with temporal differences).
Why: The anomalies (spikes, level shifts, frequency changes) manifest as distinctive patterns in first and second differences of the quantized sinusoid. A linear model on raw bytes alone cannot easily detect these temporal patterns. Adding 63 first-difference and 62 second-difference features (each quantized to 0..255 per position) gives the linear classifier direct access to derivative information, while keeping inference as fast lookup-table additions (189 features × 2 classes). The model remains a single linear layer with per-position per-value tables, so training is deterministic and inference is O(d) with tiny constant.
Failure signal: If dev accuracy does not exceed label-linear by ≥1.5 pp, the extra features are not helping or are too noisy at this quantization.
```
```python
"""label-aug-linear: linear model on raw bytes + first/second differences for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports per-position per-value lookup tables for 189 ordinal features (64 raw + 63 diff1 + 62 diff2).
Format: int32 magic 0x41554731, d=189, H=0, C=2; float32 T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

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
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d_raw = X_raw.shape
    assert d_raw == 64

    # Build augmented features: raw (64) + diff1 (63) + diff2 (62) = 189
    # Differences are computed on the original uint8 values, then shifted to 0..255
    X_aug = np.empty((n, 189), dtype=np.uint8)
    X_aug[:, :64] = X_raw
    # First differences: x[j+1] - x[j] + 128, clipped to 0..255
    diff1 = X_raw[:, 1:].astype(np.int16) - X_raw[:, :-1].astype(np.int16)
    X_aug[:, 64:127] = np.clip(diff1 + 128, 0, 255).astype(np.uint8)
    # Second differences: x[j+2] - 2*x[j+1] + x[j] + 128, clipped
    diff2 = (X_raw[:, 2:].astype(np.int16) - 2 * X_raw[:, 1:-1].astype(np.int16) + X_raw[:, :-2].astype(np.int16))
    X_aug[:, 127:] = np.clip(diff2 + 128, 0, 255).astype(np.uint8)

    # All features are ordinal; z-score per feature using training data
    enc = []
    for j in range(189):
        v = X_aug[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])

    Z = np.concatenate([E[X_aug[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape
    assert k == 189 * 256

    rng = np.random.default_rng(SEED)
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Fold per-value encodings into lookup tables T[d][256][C]
    T = np.empty((189, 256, C), dtype=np.float32)
    off = 0
    for j in range(189):
        E = enc[j]  # (256, 1)
        T[j] = (E @ W1[off:off + 1]).astype(np.float32)  # (256, C)
        off += 1

    magic = 0x41554731  # "AUG1"
    out = struct.pack("<4i", magic, 189, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-aug-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. We compute 63 first diffs and 62 second diffs on the fly,
 * then use 189 per-position 256-entry lookup tables (2 classes). */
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
    if (nw < 16 || hd[0] != 0x41554731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 189 || H != 0 || C != 2) { fprintf(stderr, "unexpected dims: d=%d H=%d C=%d\n", d, H, C); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float s[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        s[0] = b1[0]; s[1] = b1[1];

        // Raw bytes: positions 0..63
        for (int j = 0; j < 64; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            s[0] += t[0]; s[1] += t[1];
        }
        // First differences: positions 64..126 (63 diffs)
        for (int j = 0; j < 63; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j] + 128;
            if (diff < 0) diff = 0; else if (diff > 255) diff = 255;
            const float *t = T + ((long)(64 + j) * 256 + diff) * C;
            s[0] += t[0]; s[1] += t[1];
        }
        // Second differences: positions 127..188 (62 diffs)
        for (int j = 0; j < 62; j++) {
            int diff2 = (int)xi[j + 2] - 2 * (int)xi[j + 1] + (int)xi[j] + 128;
            if (diff2 < 0) diff2 = 0; else if (diff2 > 255) diff2 = 255;
            const float *t = T + ((long)(127 + j) * 256 + diff2) * C;
            s[0] += t[0]; s[1] += t[1];
        }

        unsigned char best = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```