```hypothesis
Family: label-tdiff-mlp (temporal differences + 1-hidden-layer MLP).
Why: The anomalies (spike, level shift, frequency change) in quantized sinusoids create distinctive signatures in first and second differences that a linear model on raw bytes cannot capture. A small MLP on [raw, diff1, diff2] features (189 dims) should detect these non-linear temporal patterns.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-tdiff-mlp: temporal differences + 1-hidden-layer ReLU MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features per 64-byte window: 64 raw + 63 first-diff + 62 second-diff = 189.
Z-scored per feature on training data. MLP: 189 -> 32 ReLU -> 2 softmax.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic(0x54444D31), F, H, C; float32 mean[F], std[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 32, 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54444D31  # "TDM1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8 -> (n, 189) float32 [raw, diff1, diff2]."""
    n = X.shape[0]
    raw = X.astype(np.float32)
    diff1 = np.diff(raw, axis=1)                 # (n, 63)
    diff2 = np.diff(diff1, axis=1)               # (n, 62)
    return np.concatenate([raw, diff1, diff2], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X)                      # (n, 189)
    n, F = Z.shape

    # z-score per feature on training data
    mu = Z.mean(axis=0).astype(np.float32)
    sd = Z.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = softmax_grad(h @ W2 + b2, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1, gh.sum(0),
                h.T @ g + L2 * W2, g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, F, H, C; mean[F], std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.tobytes() + sd.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tdiff-mlp inference: ./infer weights.bin in.rec N
 * Features: 64 raw + 63 diff1 + 62 diff2 = 189. MLP: 189 -> 32 ReLU -> 2 softmax (argmax).
 * Weights: magic 0x54444D31, F, H, C; float32 mean[F], std[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54444D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 189 || H != 32 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *W1   = std  + F;
    const float *b1   = W1   + (long)F * H;
    const float *W2   = b1   + H;
    const float *b2   = W2   + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features (0..63)
        for (int j = 0; j < 64; j++) feat[j] = (xi[j] - mean[j]) / std[j];
        // diff1 features (64..126)
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j + 1] - (float)xi[j];
            int idx = 64 + j;
            feat[idx] = (d - mean[idx]) / std[idx];
        }
        // diff2 features (127..188)
        for (int j = 0; j < 62; j++) {
            float d1 = (float)xi[j + 1] - (float)xi[j];
            float d2 = (float)xi[j + 2] - (float)xi[j + 1];
            float dd = d2 - d1;
            int idx = 127 + j;
            feat[idx] = (dd - mean[idx]) / std[idx];
        }

        // hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```