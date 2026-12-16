```hypothesis
Family: label-temporal (linear on temporal difference features). 
Why: Anomalies are local perturbations (spikes, level shifts, frequency changes) in sinusoids; first/second differences amplify these while suppressing the smooth sinusoidal baseline. A linear model on [z-scored original, first diff, second diff] captures these with minimal parameters. 
Failure signal: dev accuracy ≤ label-linear (≈90%), meaning local differences don't separate anomalies better than per-byte features.
```
```python
"""label-temporal: linear model on original + first/second differences for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports same format as label-linear (magic 0x54424C31) but with expanded feature dimension."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]  # 64
    
    # Compute features: original (64) + first diff (63) + second diff (62) = 189
    Xf = X.astype(np.float64)
    diff1 = Xf[:, 1:] - Xf[:, :-1]           # 63
    diff2 = diff1[:, 1:] - diff1[:, :-1]     # 62
    
    # Z-score each feature group independently using training statistics
    rng = np.random.default_rng(SEED)
    
    # Original: per-byte z-score (64 features)
    enc_orig = []
    for j in range(d):
        v = Xf[:, j]
        mu, sd = v.mean(), v.std() or 1.0
        enc_orig.append(((np.arange(256) - mu) / sd)[:, None])
    
    # First diff: 63 features, range approx -255..255, z-score per position
    enc_d1 = []
    for j in range(d - 1):
        v = diff1[:, j]
        mu, sd = v.mean(), v.std() or 1.0
        # Map possible diff values (-255..255) to indices 0..510
        vals = np.arange(-255, 256, dtype=np.float64)
        enc_d1.append(((vals - mu) / sd)[:, None])
    
    # Second diff: 62 features, range approx -510..510, z-score per position
    enc_d2 = []
    for j in range(d - 2):
        v = diff2[:, j]
        mu, sd = v.mean(), v.std() or 1.0
        vals = np.arange(-510, 511, dtype=np.float64)
        enc_d2.append(((vals - mu) / sd)[:, None])
    
    # Build design matrix Z
    n = X.shape[0]
    Z_parts = []
    # Original: 64 features * 1 dim each = 64
    for j, E in enumerate(enc_orig):
        Z_parts.append(E[X[:, j]].astype(np.float32))
    # First diff: 63 features * 1 dim each = 63
    for j, E in enumerate(enc_d1):
        idx = (diff1[:, j] + 255).astype(np.int32)  # shift to 0..510
        idx = np.clip(idx, 0, 510)
        Z_parts.append(E[idx].astype(np.float32))
    # Second diff: 62 features * 1 dim each = 62
    for j, E in enumerate(enc_d2):
        idx = (diff2[:, j] + 510).astype(np.int32)  # shift to 0..1020
        idx = np.clip(idx, 0, 1020)
        Z_parts.append(E[idx].astype(np.float32))
    
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    k = Z.shape[1]  # 64 + 63 + 62 = 189
    
    # Linear model (H=0)
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    def sg(S):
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
            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Build lookup tables for inference: T[d][256][C] but we need to handle diff features differently
    # For inference, we'll compute differences on the fly and use per-position tables
    # Export format: magic, d_orig, H, C, then T_orig[64][256][C], T_d1[63][511][C], T_d2[62][1021][C], b1[C]
    # But to keep infer.c simple and compatible, we use a single flat table per input byte position
    # by precomputing the contribution of each input byte to all features.
    # Each input byte x[j] affects: orig[j], diff1[j-1], diff1[j], diff2[j-2], diff2[j-1], diff2[j]
    
    C = card["classes"]
    # Contribution of each input byte to the linear score
    # score = sum_j T[j][x[j]] + b1
    T = np.zeros((d, 256, C), dtype=np.float32)
    
    # Original features: W1[0:64, :]
    for j in range(d):
        for val in range(256):
            T[j, val, :] = enc_orig[j][val, 0] * W1[j, :]
    
    # First diff features: W1[64:127, :]
    # diff1[j] = x[j+1] - x[j] affects positions j and j+1
    for j in range(d - 1):
        w = W1[64 + j, :]  # weight for diff1[j]
        for val in range(256):
            # x[j] contributes -val to diff1[j]
            idx = (-val + 255)
            idx = max(0, min(510, idx))
            T[j, val, :] += enc_d1[j][idx, 0] * w
            # x[j+1] contributes +val to diff1[j]
            idx = (val + 255)
            idx = max(0, min(510, idx))
            T[j + 1, val, :] += enc_d1[j][idx, 0] * w
    
    # Second diff features: W1[127:189, :]
    # diff2[j] = x[j+2] - 2*x[j+1] + x[j]
    for j in range(d - 2):
        w = W1[127 + j, :]
        for val in range(256):
            # x[j] contributes +val
            idx = (val + 510)
            idx = max(0, min(1020, idx))
            T[j, val, :] += enc_d2[j][idx, 0] * w
            # x[j+1] contributes -2*val
            idx = (-2 * val + 510)
            idx = max(0, min(1020, idx))
            T[j + 1, val, :] += enc_d2[j][idx, 0] * w
            # x[j+2] contributes +val
            idx = (val + 510)
            idx = max(0, min(1020, idx))
            T[j + 2, val, :] += enc_d2[j][idx, 0] * w
    
    # Export: magic, d, H=0, C, T[d][256][C], b1[C]
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: linear model on original + first/second differences.
 * Weights format: magic(0x54424C31), d, H=0, C, T[d][256][C] (float32), b1[C] (float32).
 * ./infer weights.bin in.rec N  -> writes N output records (1 byte each) to stdout. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```