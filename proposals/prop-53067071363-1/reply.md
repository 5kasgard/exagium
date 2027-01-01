```hypothesis
Family anomfeat: extracts three feature channels (raw, 1st diff, 2nd diff) from each 64-sample window, quantizes to bytes, and trains a linear classifier via per-byte lookup tables. The temporal derivatives directly target the three anomaly types (spike→1st diff, level shift→2nd diff, freq change→both). Should beat label-linear (0.9695) by capturing temporal structure; if dev accuracy ≤0.97 the features are insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
F_CHANNELS = 3  # raw, diff1, diff2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):
    """X: (n, 64) uint8 -> (n, 192) uint8 features [raw, diff1+128, diff2+128]"""
    n, d = X.shape
    assert d == 64
    feat = np.zeros((n, F_CHANNELS * d), dtype=np.uint8)
    # Channel 0: raw
    feat[:, 0:d] = X
    # Channel 1: first difference + 128
    diff1 = np.zeros((n, d), dtype=np.int16)
    diff1[:, 0] = 0
    diff1[:, 1:] = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    feat[:, d:2*d] = np.clip(diff1 + 128, 0, 255).astype(np.uint8)
    # Channel 2: second difference + 128
    diff2 = np.zeros((n, d), dtype=np.int16)
    diff2[:, 0] = 0
    diff2[:, 1] = 0
    diff2[:, 2:] = (X[:, 2:].astype(np.int16) - 2*X[:, 1:-1].astype(np.int16) + X[:, :-2].astype(np.int16))
    feat[:, 2*d:3*d] = np.clip(diff2 + 128, 0, 255).astype(np.uint8)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Compute features
    X = compute_features(X_raw)
    n, k = X.shape  # k = 192
    assert k == F_CHANNELS * d

    rng = np.random.default_rng(SEED)
    # Linear model: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            # Softmax gradient
            logits = x @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = x.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables T[192][256][C]
    # T[f*64 + j, byte_val, c] = W[f*64 + j, c] * (byte_val contribution)
    # Since input is already quantized bytes, T[j, v, c] = W[j, c] * v? No.
    # In label-linear, T[j][v][w] = E[j][v] @ W1[off:off+E.shape[1], w]
    # Here we have no embedding; input is directly the feature bytes.
    # So score_c = sum_j W[j, c] * x[j] + b[c]
    # We can precompute T[j, v, c] = W[j, c] * v for v in 0..255.
    # But that's 192 * 256 * 2 floats = 98304, fine.
    T = np.zeros((k, 256, C), dtype=np.float32)
    for j in range(k):
        for c in range(C):
            T[j, :, c] = W[j, c] * np.arange(256, dtype=np.float32)

    # Pack weights: magic, d, F, H, C, then T, then b
    # infer.c expects: int32 magic, d, F, H, C; float32 T[F*d][256][C]; float32 b[C]
    H = 0
    header = struct.pack("<5i", MAGIC, d, F_CHANNELS, H, C)
    body = T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 3 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int k = F * d;  // 192
    long expected = 20L + 4L * k * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b = T + (long)k * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    unsigned char feat[192];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Channel 0: raw
        memcpy(feat, xi, d);
        // Channel 1: diff1 + 128
        feat[d] = 128;
        for (int j = 1; j < d; j++) {
            int v = (int)xi[j] - (int)xi[j-1] + 128;
            feat[d + j] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }
        // Channel 2: diff2 + 128
        feat[2*d] = 128;
        feat[2*d + 1] = 128;
        for (int j = 2; j < d; j++) {
            int v = (int)xi[j] - 2*(int)xi[j-1] + (int)xi[j-2] + 128;
            feat[2*d + j] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }

        // Linear score: sc[c] = b[c] + sum_j T[j, feat[j], c]
        sc[0] = b[0]; sc[1] = b[1];
        for (int j = 0; j < k; j++) {
            const float *tj = T + ((long)j * 256 + feat[j]) * C;
            sc[0] += tj[0];
            sc[1] += tj[1];
        }

        unsigned char best = (sc[1] > sc[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```