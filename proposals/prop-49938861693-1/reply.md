```hypothesis
Family: label-tdiff (temporal difference MLP). Anomalies in sinusoids (spikes, level shifts, frequency changes) manifest as distinct patterns in first/second differences. A small MLP (H=16) on explicit difference features (64 raw + 64 1st-diff + 64 2nd-diff = 192 z-scored features) captures these temporal patterns more parameter-efficiently than a generic MLP on raw bytes. Failure: dev accuracy ≤ label-linear or inference cost >2× label-linear without accuracy gain.
```
```python
"""label-tdiff: MLP on raw values + first/second differences for anomaly detection in sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features per 64-byte window: 64 raw (ordinal z-scored), 64 first diffs (diff1[0]=0, diff1[j]=x[j]-x[j-1]),
64 second diffs (diff2[0]=diff2[1]=0, diff2[j]=x[j]-2x[j-1]+x[j-2]). Total 192 features.
MLP: 192 -> H=16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: int32 magic 0x54444946, d=64, H, C, nfeat=192; float32 mean[192], std[192], W1[192,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):
    """X: (n, 64) uint8. Returns (n, 192) float32 features: raw, diff1, diff2."""
    n = X.shape[0]
    nfeat = 192
    feat = np.zeros((n, nfeat), dtype=np.float32)
    # Raw values (0..63)
    feat[:, :64] = X.astype(np.float32)
    # First differences (64..127): diff1[0]=0, diff1[j]=x[j]-x[j-1] for j=1..63
    feat[:, 64] = 0.0
    feat[:, 65:128] = (X[:, 1:].astype(np.float32) - X[:, :-1].astype(np.float32))
    # Second differences (128..191): diff2[0]=diff2[1]=0, diff2[j]=x[j]-2x[j-1]+x[j-2] for j=2..63
    feat[:, 128] = 0.0
    feat[:, 129] = 0.0
    feat[:, 130:192] = (X[:, 2:].astype(np.float32) - 2*X[:, 1:-1].astype(np.float32) + X[:, :-2].astype(np.float32))
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    # Compute features
    Z = compute_features(X)  # (n, 192)
    n, nfeat = Z.shape
    assert nfeat == 192

    # Per-feature z-scoring stats on training data
    mean = Z.mean(axis=0).astype(np.float32)
    std = Z.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((Z - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Init weights
    W1 = (rng.uniform(-1, 1, (nfeat, H)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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
            a = z @ W1 + b1          # (batch, H)
            h = np.maximum(a, 0)     # ReLU
            logits = h @ W2 + b2     # (batch, C)
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)
            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (a > 0)  # (batch, H)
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
    # Header: magic, d, H, C, nfeat (5 int32)
    # Then: mean[nfeat], std[nfeat], W1[nfeat*H], b1[H], W2[H*C], b2[C] (all float32)
    magic = 0x54444946  # "TDIF"
    header = struct.pack("<5i", magic, d, H, C, nfeat)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tdiff: MLP on raw + first/second differences for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: int32 magic(0x54444946), d, H, C, nfeat; float32 mean[nfeat], std[nfeat],
 * W1[nfeat*H], b1[H], W2[H*C], b2[C]. Input records: d bytes each. Output: 1 byte class per record. */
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
    if (nw < 20 || hd[0] != 0x54444946) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], nfeat = hd[4];
    if (d != 64 || C != 2 || nfeat != 192 || H != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L * nfeat + (long)nfeat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + nfeat;
    const float *W1 = std + nfeat;
    const float *b1 = W1 + (long)nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute features: 64 raw, 64 diff1, 64 diff2
        // Raw (0..63)
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // First differences (64..127): feat[64]=0, feat[65+j] = xi[j+1]-xi[j] for j=0..62
        feat[64] = 0.0f;
        for (int j = 0; j < 63; j++) feat[65 + j] = (float)xi[j + 1] - (float)xi[j];
        // Second differences (128..191): feat[128]=0, feat[129]=0, feat[130+j] = xi[j+2]-2*xi[j+1]+xi[j] for j=0..61
        feat[128] = 0.0f;
        feat[129] = 0.0f;
        for (int j = 0; j < 62; j++) feat[130 + j] = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];

        // Z-score
        for (int f = 0; f < nfeat; f++) feat[f] = (feat[f] - mean[f]) / std[f];

        // First layer: acc = b1 + feat @ W1
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int f = 0; f < nfeat; f++) {
            float fval = feat[f];
            const float *w = W1 + (long)f * H;
            for (int h = 0; h < H; h++) acc[h] += fval * w[h];
        }

        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;

        // Second layer: s = b2 + acc @ W2
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hval = acc[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) s[c] += hval * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```