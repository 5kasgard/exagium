```hypothesis
Family: label-diffmlp. Anomalies in sinusoidal windows (spikes ±8σ, level shifts +6σ, frequency changes) create sharp signatures in first and second differences. A tiny MLP (8 hidden units) on concatenated [z-scored raw, diff1, diff2] features captures non-linear interactions a linear model misses, while staying extremely fast (≈1500 FLOPs/item). If dev accuracy does not exceed label-linear or CPU cost exceeds 2× label-linear, the approach fails.
```
```python
"""label-diffmlp: MLP on raw + first/second differences for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x4449464D, d, H, C, D; float32 mean/std for each of D=3d-3 features;
W1[D,H], b1[H], W2[H,C], b2[C] (row-major)."""
import json, math, struct, sys

import numpy as np

H = 8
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
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Build features: raw, diff1, diff2
    Xf = X.astype(np.float64)
    diff1 = Xf[:, 1:] - Xf[:, :-1]           # (n, d-1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]     # (n, d-2)
    D = d + (d - 1) + (d - 2)                # 3d-3

    # Compute per-feature mean/std on training data
    feats = np.concatenate([Xf, diff1, diff2], axis=1)  # (n, D)
    means = feats.mean(axis=0)
    stds = feats.std(axis=0)
    stds[stds == 0] = 1.0

    # Z-score
    Z = ((feats - means) / stds).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Xavier init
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
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            gh = g @ W2.T * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, H, C, D
    header = struct.pack("<5i", 0x4449464D, d, H, C, D)
    # means and stds for each feature group
    mean_raw = means[:d].astype(np.float32)
    std_raw = stds[:d].astype(np.float32)
    mean_d1 = means[d:d+d-1].astype(np.float32)
    std_d1 = stds[d:d+d-1].astype(np.float32)
    mean_d2 = means[d+d-1:].astype(np.float32)
    std_d2 = stds[d+d-1:].astype(np.float32)
    body = (
        mean_raw.tobytes() + std_raw.tobytes() +
        mean_d1.tobytes() + std_d1.tobytes() +
        mean_d2.tobytes() + std_d2.tobytes() +
        W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-diffmlp infer: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1).
 * Weights format: magic 0x4449464D, d, H, C, D=3d-3;
 * float32 mean_raw[d], std_raw[d], mean_d1[d-1], std_d1[d-1], mean_d2[d-2], std_d2[d-2];
 * float32 W1[D,H], b1[H], W2[H,C], b2[C] (row-major). */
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
    if (nw < 20 || hd[0] != 0x4449464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], D = hd[4];
    if (d <= 0 || H <= 0 || C <= 0 || C > 256 || D != 3 * d - 3) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 20L + 4L * (6L * d - 6 + (long)D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean_raw = p; p += d;
    const float *std_raw = p; p += d;
    const float *mean_d1 = p; p += d - 1;
    const float *std_d1 = p; p += d - 1;
    const float *mean_d2 = p; p += d - 2;
    const float *std_d2 = p; p += d - 2;
    const float *W1 = p; p += (long)D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // raw features
        for (int j = 0; j < d; j++) {
            z[j] = ((float)xi[j] - mean_raw[j]) / std_raw[j];
        }
        // first differences
        for (int j = 0; j < d - 1; j++) {
            float diff = (float)xi[j + 1] - (float)xi[j];
            z[d + j] = (diff - mean_d1[j]) / std_d1[j];
        }
        // second differences
        for (int j = 0; j < d - 2; j++) {
            float diff2 = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];
            z[d + d - 1 + j] = (diff2 - mean_d2[j]) / std_d2[j];
        }

        // first layer: h = ReLU(z @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int f = 0; f < D; f++) acc += z[f] * W1[(long)f * H + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        // second layer: s = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[(long)u * C + c];
            s[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```