```hypothesis
Family: label-cnn8 — a tiny convolutional classifier: one learned 3x3 convolution
(8 filters) over the 8x8 grid, ReLU, 2x2 max-pool, then a linear layer to 10
classes. Trained deterministically in numpy (seeded init, full-batch Adam) on
deterministic ±1-pixel shift augmentations, then exported as raw floats.
Why it should do well: optdigits is a 2D image task; conv weight sharing exploits
pixel locality that flat models (label-linear, mlp on raw bytes) cannot, and shift
augmentation adds essentially free training data to a small 2867-item train set.
Inference is ~4600 MACs/item, well under label-gbdt's 41743 Ir/item, so even a
small accuracy edge would be a new frontier point; matching label-mlp16's 0.977 at
~12k Ir would also be a gain over gbdt cost-wise.
Falsification: if dev accuracy stays <= 0.9791 (gbdt) or clearly below ~0.977, the
locality/augmentation prior does not pay off at this data size.
```

```python
"""label-cnn8: one 3x3 convolution (8 filters) + ReLU + 2x2 maxpool + linear, for 8x8
count-valued label tasks (optdigits card). python3 -s -P train.py card.json train.in
train.key weights.bin. Deterministic: fixed seed, full-batch Adam, single process.
Weights format: int32 magic 0x314E4E43, int32 F; float32 K[F][9], b[F], W2[128][10], b2[10].
Input pixels are scaled by /16. Zero padding ring on the 8x8 grid."""
import json, struct, sys

import numpy as np

MAGIC = 0x314E4E43
F = 8
LR, L2, EPOCHS, SEED = 1e-2, 1e-4, 100, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def shift_grids(X, dy, dx):
    n = X.shape[0]
    pad = np.zeros((n, 10, 10), np.float32)
    pad[:, 1 + dy:9 + dy, 1 + dx:9 + dx] = X
    return pad[:, 1:9, 1:9]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64, "this family expects an 8x8 grid"
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 8, 8)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = Xb.astype(np.float32) / 16.0
    rng = np.random.default_rng(SEED)

    # deterministic +/-1 pixel shift augmentation (9 views)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    Xa = np.concatenate([shift_grids(X, dy, dx) for dy, dx in shifts], axis=0)
    ya = np.tile(y, len(shifts))
    n = Xa.shape[0]

    # im2col with one zero ring: cols[i, p, :] is the 3x3 patch around output pixel p
    pad = np.zeros((n, 10, 10), np.float32)
    pad[:, 1:9, 1:9] = Xa
    cols = np.stack([pad[:, r:r + 8, c:c + 8].reshape(n, 64)
                     for r in range(8) for c in range(8)], axis=2)  # (n, 64, 9)

    K = (rng.uniform(-1, 1, (F, 9)) * np.sqrt(6.0 / 9)).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (128, C)) * np.sqrt(6.0 / 128)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [K, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    onehot = np.zeros((n, C), np.float32)
    onehot[np.arange(n), ya] = 1.0
    t = 0
    for _ in range(EPOCHS):
        A = cols @ K.T + b                      # (n, 64, F)
        Ar = A.reshape(n, 8, 8, F)
        mask = Ar > 0
        Ar = Ar * mask
        w = Ar.reshape(n, 4, 2, 4, 2, F).reshape(n, 4, 4, 4, F)
        flat = w.max(2).reshape(n, 128)
        logits = flat @ W2 + b2
        S = logits - logits.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = ((P - onehot) / n).astype(np.float32)
        dW2 = flat.T @ G + L2 * W2
        db2 = G.sum(0)
        dflat = (G @ W2.T).reshape(n, 4, 4, F)
        dw = (w == dflat[:, :, :, None, :]) * dflat[:, :, :, None, :]
        dAr = dw.reshape(n, 4, 2, 4, 2, F).reshape(n, 8, 8, F)
        dA = (dAr * mask).reshape(n, 64, F)
        dK = dA.reshape(n * 64, F).T @ cols.reshape(n * 64, 9) + L2 * K
        db = dA.sum((0, 1))
        t += 1
        for p, gr, (m, v) in zip(params, [dK, db, dW2, db2], state):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<2i", MAGIC, F)
    out += K.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn8: ./infer weights.bin in.rec N
 * 8x8 input records (64 bytes, counts 0..16, /16.0). One 3x3 conv (zero ring, F filters),
 * ReLU, 2x2 maxpool, linear to C classes, argmax (first max wins). One output byte.
 * Weights: int32 magic 0x314E4E43, int32 F, float32 K[F][9], b[F], W2[128][10], b2[10]. */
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
    if (nw < 8 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1];
    if (F < 1 || F > 64 || nw != 8 + 4L * ((long)F * 10 + 1290)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *K = (const float *)(hd + 2), *b = K + 9L * F;
    const float *W2 = b + F, *b2 = W2 + 128L * 10;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv[8 * 8 * 64 > 0 ? 8 * 8 * 64 : 1]; /* F <= 64 */
    float h[128], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int f = 0; f < F; f++)
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++) {
                    float sum = b[f];
                    const float *kk = K + (long)f * 9;
                    for (int dr = -1; dr <= 1; dr++)
                        for (int dc = -1; dc <= 1; dc++) {
                            int rr = r + dr, cc = c + dc;
                            if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                                sum += kk[(dr + 1) * 3 + (dc + 1)] * xi[rr * 8 + cc] / 16.0f;
                        }
                    conv[(r * 8 + c) * F + f] = sum > 0.0f ? sum : 0.0f;
                }
        for (int pr = 0; pr < 4; pr++)
            for (int pc = 0; pc < 4; pc++)
                for (int f = 0; f < F; f++) {
                    float m = conv[((2 * pr) * 8 + 2 * pc) * F + f];
                    float v = conv[((2 * pr) * 8 + 2 * pc + 1) * F + f]; if (v > m) m = v;
                    v = conv[((2 * pr + 1) * 8 + 2 * pc) * F + f]; if (v > m) m = v;
                    v = conv[((2 * pr + 1) * 8 + 2 * pc + 1) * F + f]; if (v > m) m = v;
                    h[(pr * 4 + pc) * F + f] = m;
                }
        for (int c = 0; c < 10; c++) s[c] = b2[c];
        for (int u = 0; u < 128; u++) {
            float hu = h[u];
            for (int c = 0; c < 10; c++) s[c] += hu * W2[(long)u * 10 + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```