```hypothesis
Family: label-tcn1 (Temporal ConvNet 1-layer MLP on handcrafted temporal features).
Why: Anomalies in quantized sinusoids (spikes, level shifts, frequency changes) create local temporal discontinuities invisible to per-byte linear models. First/second differences expose these; a tiny ReLU MLP (16 units) on 189 features (64 raw + 63 diff1 + 62 diff2) captures them with minimal compute.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or CPU cost > 2× label-linear.
```
```python
"""label-tcn1: MLP on raw bytes + first/second differences for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 50
MAGIC = 0x54434E31  # "TCN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 189) float32 features."""
    n, d = X_bytes.shape
    # Normalize raw bytes to [-1, 1]
    x = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)
    # First differences: 63
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # Second differences: 62
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    # Concatenate: 64 + 63 + 62 = 189
    feats = np.concatenate([x, diff1, diff2], axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    F = 3 * d - 3  # 189 for d=64

    rng = np.random.default_rng(SEED)

    # Extract features
    X_feat = extract_features(X_bytes)  # (n, F)
    n = X_feat.shape[0]

    # Standardize per feature on full training set (deterministic)
    feat_mean = X_feat.mean(axis=0).astype(np.float32)
    feat_std = X_feat.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-8] = 1.0
    X_norm = ((X_feat - feat_mean) / feat_std).astype(np.float32)

    # Init weights
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Backward
            g = softmax_grad(logits, yy)  # (B, C)
            g_W2 = h_relu.T @ g + L2 * W2
            g_b2 = g.sum(0)
            gh = g @ W2.T * (h > 0)  # (B, H)
            g_W1 = z.T @ gh + L2 * W1
            g_b1 = gh.sum(0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C, F; feat_mean[F], feat_std[F]; W1[F,H], b1[H], W2[H,C], b2[C]
    header = struct.pack("<5i", MAGIC, d, H, C, F)
    body = (
        feat_mean.astype("<f4").tobytes() +
        feat_std.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: 64 raw (normed) + 63 diff1 + 62 diff2 = 189.
 * One hidden ReLU layer (16 units), 2-class softmax -> argmax byte. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    if (d != 64 || H != 16 || C != 2 || F != 189) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 5);
    const float *feat_std  = feat_mean + F;
    const float *W1        = feat_std + F;
    const float *b1        = W1 + (long)F * H;
    const float *W2        = b1 + H;
    const float *b2        = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Raw normalized [-1,1]
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - 127.5f) / 127.5f;
        }
        // First differences (63)
        for (int j = 0; j < d - 1; j++) {
            feat[d + j] = feat[j + 1] - feat[j];
        }
        // Second differences (62)
        for (int j = 0; j < d - 2; j++) {
            feat[d + (d - 1) + j] = feat[d + j + 1] - feat[d + j];
        }

        // Standardize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```