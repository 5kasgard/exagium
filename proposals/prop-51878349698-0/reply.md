```hypothesis
Family: label-resid (local-derivative feature linear model). Features per window: the raw byte, the
clipped first difference (x[j]-x[j-1]), and the clipped second difference (Laplacian), each z-free and
fed to a plain multinomial logistic regression trained with full-batch Adam.
Why it should win: the anomalies are local, high-frequency events — spikes give huge first/second
differences, level shifts give a sustained one-signed first difference, frequency changes inflate the
second difference — while the baseline sinusoid is smooth and low-frequency. Raw-byte linear models
must learn this via many correlated weights; differencing exposes it in three cheap per-byte codes.
Cost: ~3 table lookups per byte in infer, similar order to label-linear but a far smaller effective
parameter space, so training is seconds and inference stays cheap.
Falsifier: if dev accuracy of label-resid is <= label-linear's dev accuracy (or below the majority
floor), the derivative features do not carry the signal and the family should be dropped.
```

```python
"""label-resid: multinomial logistic regression on raw byte, first difference, second difference.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed full-batch Adam, no RNG)
Weights file: int32 magic 0x31534452 ("RDS1"), d, nb, C; int32 sizes[nb]; float32 T_b[code][C] per block
(blocks: byte value 0..255, first diff +255 -> 0..510, second diff +255 -> 0..510); float32 bias[C]."""
import json, struct, sys

import numpy as np

SEED = 0  # unused; everything is deterministic
ITERS, LR, L2 = 4000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def codes(X):
    x = X.astype(np.int32)
    d1 = np.zeros_like(x)
    d1[:, 1:] = x[:, 1:] - x[:, :-1]
    d2 = np.zeros_like(x)
    d2[:, 2:] = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    return [np.clip(x, 0, 255), np.clip(d1, -255, 255) + 255, np.clip(d2, -255, 255) + 255]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    blocks = codes(X)
    sizes = [256, 511, 511]
    offs = np.cumsum([0] + sizes[:-1])

    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    W = np.zeros((sum(sizes), C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    for t in range(1, ITERS + 1):
        S = blocks[0] + offs[0]  # n x d feature indices, one per block
        S = np.stack([blocks[j] + offs[j] for j in range(3)], axis=1)  # n x 3
        logits = W[S] .sum(axis=1) + b  # n x C
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n  # n x C
        gW = np.zeros_like(W)
        for j in range(3):
            np.add.at(gW, S[:, j], G)
        gW += L2 * W
        gb = G.sum(axis=0)
        mW = b1c * mW + (1 - b1c) * gW; vW = b2c * vW + (1 - b2c) * gW * gW
        mb = b1c * mb + (1 - b1c) * gb; vb = b2c * vb + (1 - b2c) * gb * gb
        W -= LR * (mW / (1 - b1c ** t)) / (np.sqrt(vW / (1 - b2c ** t)) + eps)
        b -= LR * (mb / (1 - b1c ** t)) / (np.sqrt(vb / (1 - b2c ** t)) + eps)

    out = struct.pack("<4i", 0x31534452, d, 3, C) + struct.pack("<3i", *sizes)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: logistic regression over raw byte / first diff / second diff codes.
 * ./infer weights.bin in.rec N  -> N one-byte class records on stdout.
 * Weights format: see train.py (magic RDS1, d, nb, C, sizes[nb], tables, bias). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28 || memcmp(wb, "RDS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, nb, C;
    memcpy(&d, wb + 4, 4); memcpy(&nb, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || nb < 1 || nb > 16 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t sizes[16]; long total = 0;
    if (nw < 16 + 4L * nb) { fprintf(stderr, "bad weights size\n"); return 3; }
    for (int i = 0; i < nb; i++) {
        memcpy(&sizes[i], wb + 16 + 4L * i, 4);
        if (sizes[i] < 1) { fprintf(stderr, "bad block size\n"); return 3; }
        total += sizes[i];
    }
    long need = 16 + 4L * nb + 4L * total * C + 4L * C;
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(wb + 16 + 4L * nb);
    const float *bias = T + total * C;
    /* per-block table offsets */
    long toff[16]; toff[0] = 0;
    for (int i = 1; i < nb; i++) toff[i] = toff[i - 1] + sizes[i - 1];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    long pos = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        pos += 4;
        const unsigned char *r = x + pos;
        pos += k;
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        int prev = 0, prev2 = 0;
        for (int j = 0; j < d; j++) {
            int v = r[j];
            int d1 = j ? v - prev : 0;
            int d2 = j > 1 ? v - 2 * prev + prev2 : 0;
            if (d1 < -255) d1 = -255; if (d1 > 255) d1 = 255;
            if (d2 < -255) d2 = -255; if (d2 > 255) d2 = 255;
            long codes[3];
            codes[0] = toff[0] + (long)(v & 255) * C;
            codes[1] = toff[1] + (long)(d1 + 255) * C;
            codes[2] = toff[2] + (long)(d2 + 255) * C;
            prev2 = prev; prev = v;
            for (int c = 0; c < C; c++) acc[c] += T[codes[0] + c] + T[codes[1] + c] + T[codes[2] + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```