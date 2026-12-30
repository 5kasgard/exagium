```hypothesis
Family: diff-mlp. A small MLP on raw bytes plus first differences (127 features) captures local irregularities (spikes, level shifts, frequency changes) better than raw bytes alone. One hidden ReLU layer (32 units) adds non-linearity for the three anomaly types. Expect ~0.985 dev accuracy at ~15k instructions/item. If accuracy ≤ label-linear (~0.97) or cost >30k, the hypothesis fails.
```

```python
"""diff-mlp: MLP on per-position z-scored raw bytes and first differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic, d, H, C, means[127], stds[127], W1[127,H], b1[H], W2[H,C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

H = 32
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
    n, d = X_raw.shape
    # first differences
    X_diff = X_raw[:, 1:].astype(np.float32) - X_raw[:, :-1].astype(np.float32)
    # concatenate: raw (64) + diff (63) = 127 features
    X = np.concatenate([X_raw.astype(np.float32), X_diff], axis=1)
    D = X.shape[1]  # 127
    rng = np.random.default_rng(SEED)
    # per-feature z-score on all training data
    means = X.mean(axis=0, dtype=np.float32)
    stds = X.std(axis=0, dtype=np.float32)
    stds[stds == 0] = 1.0
    Z = ((X - means) / stds).astype(np.float32)
    # init
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<4i", 0x444D4C50, D, H, C)  # magic 'DMLP'
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* diff-mlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Computes 63 first differences on the fly.
 * Normalizes 127 features with stored means/stds, runs MLP (127->32 ReLU->2), outputs argmax class byte. */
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
    if (nw < 16 || hd[0] != 0x444D4C50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || D != 127) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * D + (long)D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *means = (const float *)(hd + 4);
    const float *stds = means + D;
    const float *W1 = stds + D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // raw bytes
        for (int j = 0; j < 64; j++) feat[j] = (xi[j] - means[j]) / stds[j];
        // first differences
        for (int j = 0; j < 63; j++) {
            float diff = (float)xi[j + 1] - (float)xi[j];
            int idx = 64 + j;
            feat[idx] = (diff - means[idx]) / stds[idx];
        }
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int d = 0; d < D; d++) sum += feat[d] * W1[(long)d * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```