```hypothesis
Family: label-dft-linear. The anomalies (spike, level shift, frequency change) create distinct spectral signatures in a noisy sinusoid. A linear model on 16 handcrafted DFT features (real/imag of bins 1–8) concentrates signal energy, is phase-invariant, and reduces input dimension from 64 to 16. This should beat raw-byte linear on accuracy with far fewer multiply-adds. If dev accuracy does not exceed label-linear by ≥0.5%, the hypothesis fails.
```
```python
"""label-dft-linear: linear model on 16 DFT features (bins 1–8) for 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x4446544C, F=16, C=2, d=64
  float32 mean[F], std[F]
  float32 basis[F][d]   (row-major: each row is cos/sin for one DFT bin)
  float32 W[F][C], b[C]"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4446544C  # "LDFT"
F, C, d = 16, 2, 64
# DFT bins to use (1..8) -> 8 bins * 2 (real,imag) = 16 features
BINS = list(range(1, 9))

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded -> x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def dft_features(X_bytes):
    # X_bytes: (n, 64) uint8
    X = dequantize(X_bytes)  # (n, 64)
    n = X.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    # precompute basis
    t = np.arange(d, dtype=np.float32)
    for idx, k in enumerate(BINS):
        omega = 2.0 * math.pi * k / d
        cos_basis = np.cos(omega * t)
        sin_basis = np.sin(omega * t)
        # real part = sum x[t] * cos, imag = -sum x[t] * sin (numpy rfft convention)
        feats[:, 2*idx]   = X @ cos_basis
        feats[:, 2*idx+1] = -X @ sin_basis
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == d
    assert card["classes"] == C
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Z = dft_features(X_bytes)
    # standardize
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    n, k = Z.shape
    assert k == F
    rng = np.random.default_rng(SEED)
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
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # build basis matrix (F x d) for storage
    basis = np.zeros((F, d), dtype=np.float32)
    t_arr = np.arange(d, dtype=np.float32)
    for idx, k in enumerate(BINS):
        omega = 2.0 * math.pi * k / d
        basis[2*idx]   = np.cos(omega * t_arr)
        basis[2*idx+1] = -np.sin(omega * t_arr)
    # pack weights
    out = struct.pack("<4i", MAGIC, F, C, d)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += basis.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x4446544C, F=16, C=2, d=64
 *   float32 mean[F], std[F]
 *   float32 basis[F][d] (row-major)
 *   float32 W[F][C], b[C] */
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
    if (nw < 16 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F != 16 || C != 2 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L*(F + F + (long)F*d + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *basis = std + F;
    const float *W = basis + (long)F * d;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // dequantize and compute features: feat[f] = sum_t (x[t]*basis[f][t]) then standardize
        for (int f = 0; f < F; f++) {
            float acc = 0.0f;
            const float *bf = basis + (long)f * d;
            for (int t = 0; t < d; t++) {
                float xf = (xi[t] / 255.0f) * 8.0f - 4.0f;
                acc += xf * bf[t];
            }
            feat[f] = (acc - mean[f]) / std[f];
        }
        // linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[(long)f * C + c];
            score[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```