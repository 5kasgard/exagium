```hypothesis
Family: label-diffmlp. Anomalies in sinusoids (spikes, level shifts, frequency changes) produce characteristic signatures in first/second differences. Augmenting the 64 raw bytes with 63 first-differences and 62 second-differences (189 features total) lets a shallow MLP detect these via the same per-position lookup-table structure. Failure: dev accuracy ≤ label-linear or inference cost >2× label-linear.
```
```python
"""label-diffmlp: Table family with raw + difference features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: 64 raw bytes + 63 first differences + 62 second differences = 189 positions.
All treated as ordinal, z-scored per position. One hidden ReLU layer (H=16).
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Exported: magic 0x44494646, d=64, vd=189, H, C; float32 T[vd][256][W], b1[W], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # "DIFF"
D_RAW = 64
VD = 189  # 64 + 63 + 62


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_raw):
    """X_raw: (n, 64) uint8. Returns (n, 189) float32 features."""
    n = X_raw.shape[0]
    X = X_raw.astype(np.float32)
    # First differences: 63 values
    diff1 = X[:, 1:] - X[:, :-1] + 128.0  # center at 128
    diff1 = np.clip(diff1, 0, 255)
    # Second differences: 62 values
    diff2 = diff1[:, 1:] - diff1[:, :-1] + 128.0
    diff2 = np.clip(diff2, 0, 255)
    # Concatenate: raw (64) + diff1 (63) + diff2 (62) = 189
    feats = np.concatenate([X, diff1, diff2], axis=1)
    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and card["input"]["bytes"] == D_RAW

    rng = np.random.default_rng(SEED)
    # Compute features
    X_feat = compute_features(X_raw)  # (n, VD)
    n, vd = X_feat.shape
    assert vd == VD

    # Per-position z-scoring for ordinal features
    enc = []
    for j in range(vd):
        v = X_feat[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        # Lookup table for 256 possible byte values (0-255)
        enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
    
    # Z is (n, vd) - each feature z-scored
    Z = np.concatenate([E[X_feat[:, j].astype(np.int32)] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    k = Z.shape[1]  # = vd
    W = H  # hidden size

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    W2 = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / W)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            
            # Forward
            a = z @ W1 + b1          # (batch, W)
            h = np.maximum(a, 0)     # ReLU
            logits = h @ W2 + b2     # (batch, C)
            
            # Softmax gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)
            
            # Backprop
            gh = g @ W2.T * (a > 0)  # (batch, W)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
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

    # Build lookup tables T: for each virtual position j (0..VD-1), for each byte value 0..255, W floats
    # T[j, val, w] = E_j[val] * W1[j, w]  where E_j is (256,1) z-score for position j
    T = np.zeros((VD, 256, W), dtype=np.float32)
    for j in range(VD):
        T[j] = (enc[j] @ W1[j:j+1, :]).astype(np.float32)  # (256, W)

    # Pack weights
    # Header: magic, d_raw, vd, H, C (5 int32)
    header = struct.pack("<5i", MAGIC, D_RAW, VD, H, C)
    # T: VD * 256 * W floats
    # b1: W floats
    # W2: H * C floats (H=W)
    # b2: C floats
    out = header + T.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diffmlp: ./infer weights.bin in.rec N
 * Input: 64-byte records. Computes 63 first-diffs + 62 second-diffs (189 features total).
 * Weights: magic 0x44494646, d_raw=64, vd=189, H, C. Tables T[vd][256][W], b1[W], W2[H][C], b2[C].
 * Output: one byte per record (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_raw = hd[1], vd = hd[2], H = hd[3], C = hd[4];
    int W = H;  // hidden size
    if (d_raw != 64 || vd != 189 || C < 1 || C > 256 || H < 1) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 20L + 4L * ((long)vd * 256 * W + W + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)vd * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *h = malloc(sizeof(float) * W);
    float *s = malloc(sizeof(float) * C);
    unsigned char feats[189];  // 64 raw + 63 diff1 + 62 diff2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d_raw) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_raw); return 3; }

        // Raw features (64)
        for (int j = 0; j < d_raw; j++) feats[j] = xi[j];
        // First differences (63): xi[j+1] - xi[j] + 128, clipped
        for (int j = 0; j < d_raw - 1; j++) {
            int d = (int)xi[j+1] - (int)xi[j] + 128;
            feats[64 + j] = (unsigned char)(d < 0 ? 0 : (d > 255 ? 255 : d));
        }
        // Second differences (62): diff1[j+1] - diff1[j] + 128, clipped
        for (int j = 0; j < d_raw - 2; j++) {
            int d1 = (int)xi[j+2] - (int)xi[j+1];
            int d0 = (int)xi[j+1] - (int)xi[j];
            int d = d1 - d0 + 128;
            feats[64 + 63 + j] = (unsigned char)(d < 0 ? 0 : (d > 255 ? 255 : d));
        }

        // Accumulate: acc[w] = b1[w] + sum_j T[j][feats[j]][w]
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < vd; j++) {
            const float *t = T + ((long)j * 256 + feats[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        // ReLU
        for (int w = 0; w < W; w++) h[w] = acc[w] > 0.0f ? acc[w] : 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu != 0.0f) {
                for (int c = 0; c < C; c++) s[c] += hu * W2[(long)u * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```