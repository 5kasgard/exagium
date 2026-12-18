```hypothesis
Family: label-statlinear (statistical features + linear/MLP classifier).
Why: The anomaly types (spike, level shift, frequency change) are well-captured by a small set of handcrafted time-series statistics (mean, variance, half-window mean diff, max diff, autocorrelations, zero-crossings). A tiny MLP on these 10 features is far cheaper than per-byte tables (64×256) and more expressive than linear on raw bytes.
Failure signal: If dev accuracy ≤ label-linear (when run) or inference cost (ns/item) exceeds label-linear, the feature set or model size is not pulling its weight.
```

```python
"""label-statlinear: statistical features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed; could be tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
HIDDEN_CANDIDATES = [0, 8, 16, 32]  # 0 = linear

# Feature extraction (must match infer.c exactly)
def bytes_to_float64(buf: bytes) -> np.ndarray:
    """Convert 64 bytes to float64 signal in [-4, 4]."""
    arr = np.frombuffer(buf, dtype=np.uint8).astype(np.float64)
    return arr * (8.0 / 255.0) - 4.0

def extract_features(sig: np.ndarray) -> np.ndarray:
    """10 features from 64-sample float64 signal."""
    n = sig.shape[0]
    assert n == 64
    feats = np.empty(10, dtype=np.float64)
    # 0: mean
    feats[0] = sig.mean()
    # 1: std
    feats[1] = sig.std()
    # 2: max
    feats[2] = sig.max()
    # 3: min
    feats[3] = sig.min()
    # 4: mean first half - mean second half
    feats[4] = sig[:32].mean() - sig[32:].mean()
    # 5: max absolute first difference
    diff = np.abs(np.diff(sig))
    feats[5] = diff.max()
    # 6,7,8: autocorrelation at lag 1,2,3 (normalized)
    centered = sig - feats[0]
    var = (centered ** 2).sum()
    if var == 0:
        feats[6] = feats[7] = feats[8] = 0.0
    else:
        for lag, idx in [(1,6),(2,7),(3,8)]:
            feats[idx] = (centered[:-lag] * centered[lag:]).sum() / var
    # 9: zero-crossing rate of centered signal
    signs = np.sign(centered)
    # ignore zeros
    signs = signs[signs != 0]
    if len(signs) > 1:
        feats[9] = (signs[:-1] != signs[1:]).sum() / (len(signs) - 1)
    else:
        feats[9] = 0.0
    return feats

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X_feat, y, H, rng):
    n, d = X_feat.shape
    C = 2
    if H:
        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((d, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_feat[idx], y[idx]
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
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def evaluate(X_feat, y, params, H):
    if H:
        W1, b1, W2, b2 = params
        a = X_feat @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = X_feat @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    # Build feature matrix
    X_list = []
    for rec in train_recs:
        sig = bytes_to_float64(rec)
        X_list.append(extract_features(sig))
    X_feat = np.stack(X_list).astype(np.float32)  # (n, 10)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    n = X_feat.shape[0]
    # Tuning split: last 20% (file order)
    split = int(0.8 * n)
    X_tr, X_tune = X_feat[:split], X_feat[split:]
    y_tr, y_tune = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_H, best_acc = 0, -1.0
    for H in HIDDEN_CANDIDATES:
        params = train_model(X_tr, y_tr, H, rng)
        acc = evaluate(X_tune, y_tune, params, H)
        if acc > best_acc:
            best_acc, best_H = acc, H
    # Retrain on all data with best_H
    final_params = train_model(X_feat, y, best_H, rng)
    # Write weights.bin
    # Format: magic(4), d(4), H(4), C(4), then row-major float32 arrays
    # if H==0: W1[d*C], b1[C]
    # if H>0:  W1[d*H], b1[H], W2[H*C], b2[C]
    d = X_feat.shape[1]
    C = 2
    magic = 0x53544C31  # "STL1"
    out = struct.pack("<4i", magic, d, best_H, C)
    if best_H == 0:
        W1, b1 = final_params
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    else:
        W1, b1, W2, b2 = final_params
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statlinear infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized signal). Output: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Feature extraction (must match train.py exactly) */
static void extract_features(const unsigned char *bytes64, float *feats) {
    double sig[64];
    for (int i = 0; i < 64; i++) {
        sig[i] = bytes64[i] * (8.0 / 255.0) - 4.0;
    }
    // 0: mean
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += sig[i];
    mean /= 64.0;
    feats[0] = (float)mean;
    // 1: std
    double var = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = sig[i] - mean;
        var += d * d;
    }
    var /= 64.0;
    feats[1] = (float)sqrt(var);
    // 2: max, 3: min
    double mx = sig[0], mn = sig[0];
    for (int i = 1; i < 64; i++) {
        if (sig[i] > mx) mx = sig[i];
        if (sig[i] < mn) mn = sig[i];
    }
    feats[2] = (float)mx;
    feats[3] = (float)mn;
    // 4: mean first half - mean second half
    double sum1 = 0.0, sum2 = 0.0;
    for (int i = 0; i < 32; i++) sum1 += sig[i];
    for (int i = 32; i < 64; i++) sum2 += sig[i];
    feats[4] = (float)(sum1/32.0 - sum2/32.0);
    // 5: max absolute first difference
    double maxdiff = 0.0;
    for (int i = 1; i < 64; i++) {
        double d = fabs(sig[i] - sig[i-1]);
        if (d > maxdiff) maxdiff = d;
    }
    feats[5] = (float)maxdiff;
    // 6,7,8: autocorrelation at lag 1,2,3 (normalized)
    double centered[64];
    for (int i = 0; i < 64; i++) centered[i] = sig[i] - mean;
    double total_var = 0.0;
    for (int i = 0; i < 64; i++) total_var += centered[i] * centered[i];
    if (total_var == 0.0) {
        feats[6] = feats[7] = feats[8] = 0.0f;
    } else {
        for (int lag = 1; lag <= 3; lag++) {
            double cov = 0.0;
            for (int i = 0; i < 64 - lag; i++) cov += centered[i] * centered[i+lag];
            feats[5+lag] = (float)(cov / total_var);
        }
    }
    // 9: zero-crossing rate of centered signal
    int nz = 0;
    double last_sign = 0.0;
    for (int i = 0; i < 64; i++) {
        double v = centered[i];
        if (v == 0.0) continue;
        double s = (v > 0.0) ? 1.0 : -1.0;
        if (nz > 0 && s != last_sign) feats[9] += 1.0;
        last_sign = s;
        nz++;
    }
    if (nz > 1) feats[9] /= (nz - 1);
    else feats[9] = 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 10 || C != 2 || H < 0 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)d * (H ? H : C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (long)H * C;
    long expected = 16 + 4L * ((long)d * (H ? H : C) + (H ? H : C) + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feats = malloc(d * sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feats);
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < d; j++) sum += feats[j] * W1[(long)j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < d; j++) sum += feats[j] * W1[(long)j * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```