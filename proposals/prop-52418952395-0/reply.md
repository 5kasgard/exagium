```hypothesis
Family: label-mlpfeat — a two-hidden-layer MLP over engineered optical-flow-style features (raw 8x8 pixels
z-scored, plus 16 4x4 block sums, 8 row sums, 8 column sums, all z-scored), softmax with Adam.
Why: optdigits accuracy is limited by the linear-ish representation; mlp2l on raw bytes already hits 0.9864,
and pooled block/row/col features give translation/ink-volume invariance that trees and linear tables lack,
so a modest MLP should match or beat label-gbdt (0.9791) at MLP-class cost (~10-40k Ir/item).
Cheap in C: features are integer sums, then 3 dense matmuls (96x128x48x10).
Failure mode: if dev accuracy stays below label-gbdt (0.9791) or exceeds ~2x its ns/item without an
accuracy gain, the engineered features do not help and the family should be dropped.
```
```python
"""label-mlpfeat: 2-hidden-layer MLP over raw pixels + 4x4 block / row / column sums, optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x464C5032, d=64, F, H1, H2, C; float32 mu[F], isc[F] (z-score),
W1[F][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] (all row-major, little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 1_500_000, 2000
H1, H2 = 128, 48


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n,64) uint8 -> float32 (n,96): raw/16 (64), 4x4 block sums/256 (16), row sums/128 (8), col sums/128 (8)."""
    f = X.astype(np.float32) / 16.0
    px = X.astype(np.float32).reshape(-1, 8, 8)
    blocks = px.reshape(-1, 2, 4, 2, 4).sum(axis=(2, 4)) / 256.0  # (n,2,2,2) -> 8? no: reshape to 16 blocks
    blocks = px.reshape(-1, 2, 4, 2, 4).sum(axis=(2, 4)).reshape(-1, 4) / 256.0
    blocks = np.concatenate([px[:, r:r + 4, c:c + 4].sum(axis=(1, 2))[:, None] for r in (0, 4) for c in (0, 4)], 1) / 256.0
    rows = px.sum(axis=2) / 128.0
    cols = px.sum(axis=1) / 128.0
    return np.concatenate([f, blocks, rows, cols], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    isc = (1.0 / sd).astype(np.float32)
    Z = ((F - mu) * isc).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    def he(a, b):
        return (rng.standard_normal((a, b)) * math.sqrt(2.0 / a)).astype(np.float32)
    W1, b1 = he(k, H1), np.zeros(H1, np.float32)
    W2, b2 = he(H1, H2), np.zeros(H2, np.float32)
    W3, b3 = he(H2, C), np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            sc = h2 @ W3 + b3
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            g2 = ((g @ W3.T) * (a2 > 0)).astype(np.float32)
            g1 = ((g2 @ W2.T) * (a1 > 0)).astype(np.float32)
            grads = [z.T @ g1 + L2 * W1, g1.sum(0), h1.T @ g2 + L2 * W2, g2.sum(0),
                     h2.T @ g + L2 * W3, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", 0x464C5032, X.shape[1], k, H1, H2)
    out += struct.pack("<i", C)
    out += mu.astype("<f4").tobytes() + isc.astype("<f4").tobytes()
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-mlpfeat inference: ./infer weights.bin in.rec N
 * Features: 64 raw pixels/16, 16 4x4 block sums/256, 8 row sums/128, 8 col sums/128; z-score; 2 ReLU layers.
 * Format (see train.py): magic 0x464C5032, d, F, H1, H2, C, then float32 mu[F], isc[F], W1[F*H1], b1[H1],
 * W2[H1*H2], b2[H2], W3[H2*C], b3[C]. Output: one byte per record, argmax class (first max wins). */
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
    if (nw < 24 || hd[0] != 0x464C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 64 || F != 96 || C < 1 || C > 256 || H1 < 1 || H2 < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long need = 24 + 4L * (2 * F + (long)F * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 6), *isc = mu + F;
    const float *W1 = isc + F, *b1 = W1 + (long)F * H1, *W2 = b1 + H1, *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2, *b3 = W3 + (long)H2 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1), *h2 = malloc(sizeof(float) * H2), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float z[96];
        for (int j = 0; j < 64; j++) z[j] = (xi[j] / 16.0f - mu[j]) * isc[j];
        float blk[16], row[8], col[8];
        for (int br = 0; br < 2; br++) for (int bc = 0; bc < 2; bc++) {
            float sum = 0;
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) sum += xi[(br * 4 + r) * 8 + bc * 4 + c];
            blk[br * 2 + bc] = (sum / 256.0f - mu[64 + br * 2 + bc]) * isc[64 + br * 2 + bc];
        }
        for (int r = 0; r < 8; r++) {
            float sum = 0;
            for (int c = 0; c < 8; c++) sum += xi[r * 8 + c];
            row[r] = (sum / 128.0f - mu[80 + r]) * isc[80 + r];
        }
        for (int c = 0; c < 8; c++) {
            float sum = 0;
            for (int r = 0; r < 8; r++) sum += xi[r * 8 + c];
            col[c] = (sum / 128.0f - mu[88 + c]) * isc[88 + c];
        }
        memcpy(z + 64, blk, sizeof blk); memcpy(z + 80, row, sizeof row); memcpy(z + 88, col, sizeof col);
        for (int u = 0; u < H1; u++) {
            float a = b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < 96; j++) a += z[j] * w[(long)j * H1];
            h1[u] = a > 0.0f ? a : 0.0f;
        }
        for (int v = 0; v < H2; v++) {
            float a = b2[v];
            const float *w = W2 + (long)v;
            for (int u = 0; u < H1; u++) a += h1[u] * w[(long)u * H2];
            h2[v] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float a = b3[c];
            const float *w = W3 + (long)c;
            for (int v = 0; v < H2; v++) a += h2[v] * w[(long)v * C];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```