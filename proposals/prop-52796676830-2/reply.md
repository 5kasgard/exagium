```hypothesis
Family: acfmlp (autocorrelation + spectral features + small MLP). The 64-sample windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) manifest as distinct changes in autocorrelation structure, spectral peaks, and local differential statistics. A fixed set of 32 handcrafted features (mean, std, min, max, autocorr lags 1–16, 1st/2nd diff stats, spike score, level-shift score, DFT magnitudes at periods 64/32/16/8) captures these invariants. A 32→16 ReLU→2 MLP on z-scored features is lightweight, deterministic, and exploits the signal structure better than per-byte linear models. Failure mode: if features are insufficiently discriminative for the specific anomaly mix, accuracy stalls near label-linear (~0.97).
```
```python
"""acfmlp: Autocorrelation/spectral features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x4143464D ('ACFM'), nfeat=32, H=16, C=2
  float32 feat_mean[32], feat_std[32]
  float32 W1[32*16], b1[16], W2[16*2], b2[2]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT, H, C = 32, 16, 2
MAGIC = 0x4143464D  # 'ACFM'

# Precompute DFT basis for periods 64,32,16,8 (k=1,2,4,8) at 64 samples
_DFT_K = np.array([1, 2, 4, 8], dtype=np.int32)
_DFT_COS = np.cos(2 * np.pi * _DFT_K[:, None] * np.arange(64) / 64).astype(np.float32)  # (4,64)
_DFT_SIN = np.sin(2 * np.pi * _DFT_K[:, None] * np.arange(64) / 64).astype(np.float32)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes64):
    """64 uint8 -> 64 float32 in ~[-4,4]"""
    return (bytes64.astype(np.float32) - 127.5) * (8.0 / 255.0)

def extract_features(X_bytes):
    """X_bytes: (n,64) uint8 -> (n,32) float32 features"""
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n,64)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)
    # 4-19: autocorr lags 1..16
    x2 = (X * X).sum(axis=1) + 1e-8
    for lag in range(1, 17):
        feats[:, 3 + lag] = (X[:, :-lag] * X[:, lag:]).sum(axis=1) / x2
    # 20-22: 1st diff mean, std, maxabs
    d1 = X[:, 1:] - X[:, :-1]
    feats[:, 20] = d1.mean(axis=1)
    feats[:, 21] = d1.std(axis=1)
    feats[:, 22] = np.abs(d1).max(axis=1)
    # 23-25: 2nd diff mean, std, maxabs
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    feats[:, 23] = d2.mean(axis=1)
    feats[:, 24] = d2.std(axis=1)
    feats[:, 25] = np.abs(d2).max(axis=1)
    # 26: spike score max |x[i] - 0.5*(x[i-1]+x[i+1])|
    spike = np.abs(X[:, 1:-1] - 0.5 * (X[:, :-2] + X[:, 2:])).max(axis=1)
    feats[:, 26] = spike
    # 27: level shift |mean(first32) - mean(last32)|
    feats[:, 27] = np.abs(X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1))
    # 28-31: DFT magnitudes at k=1,2,4,8
    # Re(X) = sum x*cos, Im(X) = -sum x*sin; mag = sqrt(Re^2+Im^2)
    re = X @ _DFT_COS.T  # (n,4)
    im = -X @ _DFT_SIN.T
    feats[:, 28:] = np.sqrt(re * re + im * im)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Features
    Z = extract_features(X_bytes)
    # Z-score per feature
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0)
    fstd[fstd == 0] = 1.0
    Z = (Z - fmean) / fstd
    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (N_FEAT, H)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B,C)
            # Backprop
            gh = g @ W2.T  # (B,H)
            gh[a <= 0] = 0  # ReLU mask
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Export weights
    out = struct.pack("<4I", MAGIC, N_FEAT, H, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* acfmlp infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1).
 * Weight format (little-endian):
 *   uint32 magic=0x4143464D, nfeat=32, H=16, C=2
 *   float32 feat_mean[32], feat_std[32]
 *   float32 W1[32*16], b1[16], W2[16*2], b2[2] */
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

/* DFT basis for k=1,2,4,8 at N=64 */
static const float dft_cos[4][64] = {
    {1.000000e+00, 9.951847e-01, 9.807853e-01, 9.569403e-01, 9.238795e-01, 8.819213e-01, 8.314696e-01, 7.730105e-01,
     7.071068e-01, 6.343933e-01, 5.555702e-01, 4.713967e-01, 3.826834e-01, 2.902847e-01, 1.950903e-01, 9.801714e-02,
     0.000000e+00, -9.801714e-02, -1.950903e-01, -2.902847e-01, -3.826834e-01, -4.713967e-01, -5.555702e-01, -6.343933e-01,
     -7.071068e-01, -7.730105e-01, -8.314696e-01, -8.819213e-01, -9.238795e-01, -9.569403e-01, -9.807853e-01, -9.951847e-01,
     -1.000000e+00, -9.951847e-01, -9.807853e-01, -9.569403e-01, -9.238795e-01, -8.819213e-01, -8.314696e-01, -7.730105e-01,
     -7.071068e-01, -6.343933e-01, -5.555702e-01, -4.713967e-01, -3.826834e-01, -2.902847e-01, -1.950903e-01, -9.801714e-02,
     0.000000e+00, 9.801714e-02, 1.950903e-01, 2.902847e-01, 3.826834e-01, 4.713967e-01, 5.555702e-01, 6.343933e-01,
     7.071068e-01, 7.730105e-01, 8.314696e-01, 8.819213e-01, 9.238795e-01, 9.569403e-01, 9.807853e-01, 9.951847e-01},
    {1.000000e+00, 9.807853e-01, 9.238795e-01, 8.314696e-01, 7.071068e-01, 5.555702e-01, 3.826834e-01, 1.950903e-01,
     0.000000e+00, -1.950903e-01, -3.826834e-01, -5.555702e-01, -7.071068e-01, -8.314696e-01, -9.238795e-01, -9.807853e-01,
     -1.000000e+00, -9.807853e-01, -9.238795e-01, -8.314696e-01, -7.071068e-01, -5.555702e-01, -3.826834e-01, -1.950903e-01,
     0.000000e+00, 1.950903e-01, 3.826834e-01, 5.555702e-01, 7.071068e-01, 8.314696e-01, 9.238795e-01, 9.807853e-01,
     1.000000e+00, 9.807853e-01, 9.238795e-01, 8.314696e-01, 7.071068e-01, 5.555702e-01, 3.826834e-01, 1.950903e-01,
     0.000000e+00, -1.950903e-01, -3.826834e-01, -5.555702e-01, -7.071068e-01, -8.314696e-01, -9.238795e-01, -9.807853e-01,
     -1.000000e+00, -9.807853e-01, -9.238795e-01, -8.314696e-01, -7.071068e-01, -5.555702e-01, -3.826834e-01, -1.950903e-01,
     0.000000e+00, 1.950903e-01, 3.826834e-01, 5.555702e-01, 7.071068e-01, 8.314696e-01, 9.238795e-01, 9.807853e-01},
    {1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01, 0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01,
     -1.000000e+00, -9.238795e-01, -7.071068e-01, -3.826834e-01, 0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01,
     1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01, 0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01,
     -1.000000e+00, -9.238795e-01, -7.071068e-01, -3.826834e-01, 0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01,
     1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01, 0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01,
     -1.000000e+00, -9.238795e-01, -7.071068e-01, -3.826834e-01, 0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01,
     1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01, 0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01},
    {1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01,
     1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01,
     1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01,
     1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01,
     1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01,
     1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01,
     1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01, 0.000000e+00, 7.071068e-01}
};
static const float dft_sin[4][64] = {
    {0.000000e+00, 9.801714e-02, 1.950903e-01, 2.902847e-01, 3.826834e-01, 4.713967e-01, 5.555702e-01, 6.343933e-01,
     7.071068e-01, 7.730105e-01, 8.314696e-01, 8.819213e-01, 9.238795e-01, 9.569403e-01, 9.807853e-01, 9.951847e-01,
     1.000000e+00, 9.951847e-01, 9.807853e-01, 9.569403e-01, 9.238795e-01, 8.819213e-01, 8.314696e-01, 7.730105e-01,
     7.071068e-01, 6.343933e-01, 5.555702e-01, 4.713967e-01, 3.826834e-01, 2.902847e-01, 1.950903e-01, 9.801714e-02,
     0.000000e+00, -9.801714e-02, -1.950903e-01, -2.902847e-01, -3.826834e-01, -4.713967e-01, -5.555702e-01, -6.343933e-01,
     -7.071068e-01, -7.730105e-01, -8.314696e-01, -8.819213e-01, -9.238795e-01, -9.569403e-01, -9.807853e-01, -9.951847e-01,
     -1.000000e+00, -9.951847e-01, -9.807853e-01, -9.569403e-01, -9.238795e-01, -8.819213e-01, -8.314696e-01, -7.730105e-01,
     -7.071068e-01, -6.343933e-01, -5.555702e-01, -4.713967e-01, -3.826834e-01, -2.902847e-01, -1.950903e-01, -9.801714e-02,
     0.000000e+00, 9.801714e-02, 1.950903e-01, 2.902847e-01, 3.826834e-01, 4.713967e-01, 5.555702e-01, 6.343933e-01},
    {0.000000e+00, 1.950903e-01, 3.826834e-01, 5.555702e-01, 7.071068e-01, 8.314696e-01, 9.238795e-01, 9.807853e-01,
     1.000000e+00, 9.807853e-01, 9.238795e-01, 8.314696e-01, 7.071068e-01, 5.555702e-01, 3.826834e-01, 1.950903e-01,
     0.000000e+00, -1.950903e-01, -3.826834e-01, -5.555702e-01, -7.071068e-01, -8.314696e-01, -9.238795e-01, -9.807853e-01,
     -1.000000e+00, -9.807853e-01, -9.238795e-01, -8.314696e-01, -7.071068e-01, -5.555702e-01, -3.826834e-01, -1.950903e-01,
     0.000000e+00, 1.950903e-01, 3.826834e-01, 5.555702e-01, 7.071068e-01, 8.314696e-01, 9.238795e-01, 9.807853e-01,
     1.000000e+00, 9.807853e-01, 9.238795e-01, 8.314696e-01, 7.071068e-01, 5.555702e-01, 3.826834e-01, 1.950903e-01,
     0.000000e+00, -1.950903e-01, -3.826834e-01, -5.555702e-01, -7.071068e-01, -8.314696e-01, -9.238795e-01, -9.807853e-01,
     -1.000000e+00, -9.807853e-01, -9.238795e-01, -8.314696e-01, -7.071068e-01, -5.555702e-01, -3.826834e-01, -1.950903e-01},
    {0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01, 1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01,
     0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01, -1.000000e+00, -9.238795e-01, -7.071068e-01, -3.826834e-01,
     0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01, 1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01,
     0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01, -1.000000e+00, -9.238795e-01, -7.071068e-01, -3.826834e-01,
     0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01, 1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01,
     0.000000e+00, -3.826834e-01, -7.071068e-01, -9.238795e-01, -1.000000e+00, -9.238795e-01, -7.071068e-01, -3.826834e-01,
     0.000000e+00, 3.826834e-01, 7.071068e-01, 9.238795e-01, 1.000000e+00, 9.238795e-01, 7.071068e-01, 3.826834e-01},
    {0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01,
     0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01,
     0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01,
     0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01,
     0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01,
     0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01,
     0.000000e+00, 7.071068e-01, 1.000000e+00, 7.071068e-01, 0.000000e+00, -7.071068e-01, -1.000000e+00, -7.071068e-01}
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x4143464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (nfeat != 32 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expect = 16 + 4L * (2 * nfeat + nfeat * H + H + H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }
    float *p = (float *)(hd + 4);
    const float *fmean = p; p += nfeat;
    const float *fstd = p; p += nfeat;
    const float *W1 = p; p += nfeat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32], hidden[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* Dequantize to float in [-4,4] */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) * (8.0f / 255.0f);
        /* Features 0-3: mean, std, min, max */
        float sum = 0, sum2 = 0, vmin = xf[0], vmax = xf[0];
        for (int j = 0; j < 64; j++) { float v = xf[j]; sum += v; sum2 += v*v; if (v < vmin) vmin = v; if (v > vmax) vmax = v; }
        feat[0] = sum / 64.0f;
        feat[1] = sqrtf(sum2 / 64.0f - feat[0]*feat[0] + 1e-8f);
        feat[2] = vmin; feat[3] = vmax;
        /* Features 4-19: autocorr lags 1..16 */
        float x2 = sum2 + 1e-8f;
        for (int lag = 1; lag <= 16; lag++) {
            float ac = 0; for (int j = 0; j < 64 - lag; j++) ac += xf[j] * xf[j+lag];
            feat[3+lag] = ac / x2;
        }
        /* Features 20-22: 1st diff mean, std, maxabs */
        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) { float d = xf[j+1] - xf[j]; d1_sum += d; d1_sum2 += d*d; float ad = fabsf(d); if (ad > d1_maxabs) d1_maxabs = ad; }
        feat[20] = d1_sum / 63.0f;
        feat[21] = sqrtf(d1_sum2 / 63.0f - feat[20]*feat[20] + 1e-8f);
        feat[22] = d1_maxabs;
        /* Features 23-25: 2nd diff mean, std, maxabs */
        float d2_sum = 0, d2_sum2 = 0, d2_maxabs = 0;
        for (int j = 0; j < 62; j++) { float d = xf[j+2] - 2*xf[j+1] + xf[j]; d2_sum += d; d2_sum2 += d*d; float ad = fabsf(d); if (ad > d2_maxabs) d2_maxabs = ad; }
        feat[23] = d2_sum / 62.0f;
        feat[24] = sqrtf(d2_sum2 / 62.0f - feat[23]*feat[23] + 1e-8f);
        feat[25] = d2_maxabs;
        /* Feature 26: spike score */
        float spike = 0;
        for (int j = 1; j < 63; j++) { float d = fabsf(xf[j] - 0.5f*(xf[j-1] + xf[j+1])); if (d > spike) spike = d; }
        feat[26] = spike;
        /* Feature 27: level shift */
        float m1 = 0, m2 = 0; for (int j = 0; j < 32; j++) m1 += xf[j]; for (int j = 32; j < 64; j++) m2 += xf[j];
        feat[27] = fabsf(m1/32.0f - m2/32.0f);
        /* Features 28-31: DFT magnitudes at k=1,2,4,8 */
        for (int ki = 0; ki < 4; ki++) {
            float re = 0, im = 0;
            const float *cos = dft_cos[ki], *sin = dft_sin[ki];
            for (int j = 0; j < 64; j++) { re += xf[j] * cos[j]; im -= xf[j] * sin[j]; }
            feat[28+ki] = sqrtf(re*re + im*im);
        }
        /* Z-score */
        for (int j = 0; j < 32; j++) feat[j] = (feat[j] - fmean[j]) / fstd[j];
        /* MLP forward: 32->16 ReLU -> 2 */
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 32; j++) acc += feat[j] * W1[j*16 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[h*2 + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```