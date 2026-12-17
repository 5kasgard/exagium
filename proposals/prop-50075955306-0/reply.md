```hypothesis
Family: label-conv1d. A tiny 1D convolution on per-position z-scored bytes captures local temporal anomalies (spike, level shift, frequency change) better than per-position linear weights. Expect higher dev accuracy than label-linear with similar CPU cost (≈2k FLOPs/item). If dev accuracy does not improve, the hypothesis fails.
```
```python
"""label-conv1d: 1D convolution on z-scored byte sequence.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights: magic 0x434F4E56, d, F, K, C; float32 mean[d], std[d], W[F][K], b[F], W2[F][C], b2[C]."""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 5           # kernel size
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / sd          # (n, d)

    # init conv weights
    W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Z.shape[0]
    steps = 0

    def forward(z):
        # z: (B, d)
        B = z.shape[0]
        out_len = d - K + 1
        conv = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            for t in range(out_len):
                conv[:, t, f] = (z[:, t:t+K] * W[f]).sum(axis=1)
        conv += b
        relu = np.maximum(conv, 0)
        pooled = relu.mean(axis=1)                 # (B, F)
        logits = pooled @ W2 + b2                   # (B, C)
        return logits, pooled, relu, conv

    def loss_grad(logits, yy):
        # cross-entropy gradient wrt logits
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, pooled, relu, conv = forward(z)
            g_logits = loss_grad(logits, yy)                # (B, C)

            # grad W2, b2
            g_W2 = pooled.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)

            # grad pooled
            g_pooled = g_logits @ W2.T                      # (B, F)

            # grad relu (same as pooled grad, averaged over time)
            out_len = d - K + 1
            g_relu = np.repeat(g_pooled[:, None, :] / out_len, out_len, axis=1)  # (B, out_len, F)
            g_relu[conv <= 0] = 0

            # grad conv weights and bias
            g_W = np.zeros_like(W)
            g_b = np.zeros_like(b)
            for f in range(F):
                for t in range(out_len):
                    g_W[f] += (z[:, t:t+K].T @ g_relu[:, t, f])
                g_b[f] = g_relu[:, :, f].sum()
            g_W += L2 * W

            # grad input (not needed for embedding update, but would be for deeper nets)

            grads = [g_W, g_b, g_W2, g_b2]
            steps += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** steps)) / (np.sqrt(v / (1 - 0.999 ** steps)) + 1e-8)

    # write weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (z-scored per position). Output: one byte class (0/1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int out_len = d - K + 1;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W  = sd + d;
    const float *b  = W + (long)F * K;
    const float *W2 = b + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *conv = malloc(sizeof(float) * out_len * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b[f];
                for (int kk = 0; kk < K; kk++) sum += z[t + kk] * W[(long)f * K + kk];
                conv[(long)t * F + f] = sum > 0 ? sum : 0;
            }
        }
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv[(long)t * F + f];
            pooled[f] = sum / out_len;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W2[(long)f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```