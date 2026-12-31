```hypothesis
Family: label-temporal-dense. Anomalies (spike, level shift, frequency change) create distinctive signatures in first/second differences that per-byte one-hot models miss. This family computes 189 dense features per window (64 bytes + 63 diff1 + 62 diff2), z-scores each feature over the training set, and trains a linear/MLP classifier with dense weights. Expects >2% dev accuracy gain over label-linear at similar cost (189×2 dense matmul vs 64 table lookups). Fails if dev accuracy ≤ label-linear + 1%.
```
```python
"""label-temporal-dense: temporal features (bytes, diff1, diff2) + dense linear/MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x54444E31, d=189, H, C; float32 mean[d], std[d], W1[d*W], b1[W]; if H: W2[H*C], b2[C] (W=H or C)."""
import json, math, struct, sys

import numpy as np

H = 32  # hidden units; 0 = linear
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54444E31  # 'T1ND' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 189) float32 features: bytes, diff1, diff2"""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)
    feats = np.empty((n, 189), dtype=np.float32)
    feats[:, :64] = X
    diff1 = X[:, 1:] - X[:, :-1]           # (n, 63)
    feats[:, 64:127] = diff1
    diff2 = diff1[:, 1:] - diff1[:, :-1]   # (n, 62)
    feats[:, 127:] = diff2
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_bytes.shape[1] == 64

    # Extract temporal features
    Z = extract_features(X_bytes)  # (n, 189)
    n, d = Z.shape
    assert d == 189

    # Per-feature z-scoring on training set
    mean = Z.mean(axis=0).astype(np.float32)
    std = Z.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (Z - mean) / std  # (n, 189)

    rng = np.random.default_rng(SEED)
    W = H if H else C
    # Xavier init
    W1 = (rng.uniform(-1, 1, (d, W)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W1 + b1
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            if H:
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C; mean[d], std[d], W1[d*W], b1[W], (W2[H*C], b2[C])
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # W1
    out += params[1].astype("<f4").tobytes()  # b1
    if H:
        out += params[2].astype("<f4").tobytes()  # W2
        out += params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal-dense infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: 64 bytes + 63 diff1 + 62 diff2 = 189.
 * Weights: magic 0x54444E31, d=189, H, C; float32 mean[d], std[d], W1[d*W], b1[W]; if H: W2[H*C], b2[C].
 * Output: one byte per record (class index). */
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
    if (nw < 16 || hd[0] != 0x54444E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != 189 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * d * W + 4L * W + (H ? 4L * H * C + 4L * C : 0);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W1 = std + d;
    const float *b1 = W1 + (long)d * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *hidden = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Features 0-63: bytes
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // Features 64-126: diff1 (63)
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        // Features 127-188: diff2 (62)
        for (int j = 0; j < 62; j++) feat[127 + j] = feat[64 + j + 1] - feat[64 + j];

        // Normalize: (feat - mean) / std
        for (int j = 0; j < d; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        // Layer 1: hidden = feat @ W1 + b1
        for (int w = 0; w < W; w++) {
            float acc = b1[w];
            for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * W + w];
            hidden[w] = acc;
        }

        const float *logits;
        if (H) {
            // ReLU
            for (int u = 0; u < H; u++) if (hidden[u] < 0.0f) hidden[u] = 0.0f;
            // Layer 2: scores = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int u = 0; u < H; u++) acc += hidden[u] * W2[(long)u * C + c];
                scores[c] = acc;
            }
            logits = scores;
        } else {
            logits = hidden;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```