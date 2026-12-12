```hypothesis
The "label-tied" family learns a single linear classifier on 4×4 patches (16 pixels) and applies it to the four non-overlapping 4×4 quadrants of the 8×8 optdigits image, averaging the resulting logits. This exploits the translation invariance of digit strokes: the same local feature (e.g., a vertical stroke) should have the same weight regardless of position. Training sees 4× more examples (data augmentation), while inference uses 4× smaller lookup tables (16×256×10 vs 64×256×10) with identical lookup count (64), improving cache behavior. Expected: >0.9613 accuracy at ≤5000 Ir/item. Failure mode: if digit alignment varies significantly, rigid quadrants hurt and accuracy falls below label-linear.
```

```python
import json, math, struct, sys

import numpy as np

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
    C = card["classes"]
    n, d = X.shape
    assert d == 64, "Expected 64-byte input for 8x8 optdigits"

    # Reshape to 8x8 and extract 4 non-overlapping 4x4 patches (row-major)
    X_img = X.reshape(n, 8, 8)
    patches = []
    for r in (0, 4):
        for c in (0, 4):
            patches.append(X_img[:, r:r+4, c:c+4].reshape(n, 16))
    X_patch = np.concatenate(patches, axis=0)   # (4*n, 16)
    y_patch = np.tile(y, 4)                     # (4*n,)

    # All 16 features are ordinal
    rng = np.random.default_rng(SEED)
    enc = []
    for j in range(16):
        v = X_patch[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])

    Z = np.concatenate([E[X_patch[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n2, k = Z.shape
    assert k == 16

    # Linear model (H=0)
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n2))):
        order = rng.permutation(n2)
        for s in range(0, n2, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y_patch[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables T[16][256][C]
    T = np.zeros((16, 256, C), dtype=np.float32)
    for j in range(16):
        T[j] = (enc[j] @ W1[j:j+1, :]).astype(np.float32)

    # Export: magic "TIED" (0x54494544), d=16, H=0, C
    magic = 0x54494544
    out = struct.pack("<4i", magic, 16, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (nw < 16 || hd[0] != 0x54494544) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H != 0 || C != 10) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + (long)d * 256 * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *patch_logits = malloc(sizeof(float) * C);
    float *avg_logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int c = 0; c < C; c++) avg_logits[c] = 0.0f;

        for (int pr = 0; pr < 2; pr++) {
            for (int pc = 0; pc < 2; pc++) {
                for (int c = 0; c < C; c++) patch_logits[c] = b1[c];
                for (int r = 0; r < 4; r++) {
                    for (int c = 0; c < 4; c++) {
                        int global_idx = (pr * 4 + r) * 8 + (pc * 4 + c);
                        unsigned char pixel = xi[global_idx];
                        int patch_pos = r * 4 + c;
                        const float *t = T + ((long)patch_pos * 256 + pixel) * C;
                        for (int c2 = 0; c2 < C; c2++) patch_logits[c2] += t[c2];
                    }
                }
                for (int c = 0; c < C; c++) avg_logits[c] += patch_logits[c];
            }
        }
        for (int c = 0; c < C; c++) avg_logits[c] *= 0.25f;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (avg_logits[c] > avg_logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```