```hypothesis
Family: label-cnn — a small deterministic convolutional net (16 learned 3x3 filters + ReLU, 2x2 max-pool, linear classifier) trained with Adam in numpy, with fixed zero-padded ±1 shift augmentation (optdigits digits are translation-sensitive; conv weight sharing exploits the 8x8 spatial structure that per-byte table models like label-linear/mlp16 cannot).
Expected: dev accuracy above label-gbdt's 0.9791 (shift augmentation typically gives ~0.98+ on optdigits), at inference cost near ~15-25k Ir/item (≈12k MACs: conv 9216 + pool + fc 2560), i.e. cheaper than gbdt too.
Falsified if: dev accuracy < 0.9791, or Ir/item exceeds 41743, or reproduce (two trainings) does not give byte-identical weights.
Hyperparameters are hardcoded (no tuning-split choices needed), seed fixed, single-threaded, so determinism holds.
```
```python
"""label-cnn: small deterministic CNN for 8x8 fixed-size label items (optdigits).
python3 -s -P train.py card.json train.in train.key weights.bin   (seed 1, single thread, stdlib+numpy)
Architecture: conv 3x3 (zero pad 1) x F=16 filters -> ReLU -> 2x2 max-pool -> linear (256->C).
Training: fixed ±1-pixel zero-padded shift augmentation (x5), Adam lr 2e-3, L2 1e-4, batch 64, 60 epochs.
Weights format: int32 magic 0x434E4E31, F, C, 0; then float32 W1[F][9], b1[F], W2[256][C], b2[C].
"""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

MAGIC = 0x434E4E31
F = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 2e-3, 1e-4, 64, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(img):
    """img (m,8,8) float32 -> patches (m,64,9) for 3x3 zero-padded convolution."""
    m = img.shape[0]
    p = np.zeros((m, 10, 10), np.float32)
    p[:, 1:9, 1:9] = img
    out = np.empty((m, 64, 9), np.float32)
    idx = 0
    for y in range(8):
        for x in range(8):
            ki = 0
            for ky in range(3):
                for kx in range(3):
                    out[:, idx, ki] = p[:, y + ky, x + kx]
                    ki += 1
            idx += 1
    return out


def main():
    card = json.load(open(sys.argv[1]))
    if card["input"]["bytes"] != 64:
        raise SystemExit("label-cnn expects 64-byte (8x8) items")
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 8, 8)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # fixed shift augmentation
    imgs, labs = [], []
    for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        p = np.zeros((n, 10, 10), np.uint8)
        p[:, 1:9, 1:9] = X
        imgs.append(p[:, 1 + dy:9 + dy, 1 + dx:9 + dx].copy())
        labs.append(y)
    Xa = np.concatenate(imgs).astype(np.float32)
    ya = np.concatenate(labs)
    m = Xa.shape[0]
    Xc = im2col(Xa)  # (m,64,9)

    W1 = rng.normal(0.0, math.sqrt(2.0 / 9), (F, 9)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = rng.normal(0.0, math.sqrt(2.0 / 256), (256, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(m)
        for s in range(0, m, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xc[idx], ya[idx]
            B = len(yb)
            # forward
            a = xb @ W1.T + b1                      # (B,64,F)
            h = np.maximum(a, 0.0)
            hr = h.reshape(B, 8, 8, F)
            p = np.maximum(np.maximum(hr[:, 0::2, 0::2], hr[:, 1::2, 0::2]),
                           np.maximum(hr[:, 0::2, 1::2], hr[:, 1::2, 1::2]))
            flat = p.reshape(B, 256)
            sc = flat @ W2 + b2                     # (B,C)
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(B), yb] -= 1.0
            g = (P / B).astype(np.float32)
            # backward
            gW2 = flat.T @ g + L2 * W2
            gb2 = g.sum(0)
            gflat = (g @ W2.T).reshape(B, 4, 4, F)
            ghr = np.zeros((B, 8, 8, F), np.float32)
            for oy in (0, 1):
                for ox in (0, 1):
                    mask = (hr[:, oy::2, ox::2] == p).astype(np.float32)
                    ghr[:, oy::2, ox::2] += gflat * mask
            gh = ghr.reshape(B, 64, F)
            gW1 = np.einsum("bpf,bpk->fk", gh, xb) + L2 * W1
            gb1 = gh.sum(0)
            # Adam
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (prm, gr) in enumerate(zip(params, grads)):
                mo, vo = state[i]
                mo *= 0.9; mo += 0.1 * gr
                vo *= 0.999; vo += 0.001 * gr * gr
                prm -= LR * (mo / (1 - 0.9 ** t)) / (np.sqrt(vo / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * 3x3 conv (zero pad 1) + ReLU (F filters) -> 2x2 max-pool -> linear -> argmax class.
 * Weights: int32 magic 0x434E4E31, F, C, 0; float32 W1[F*9], b1[F], W2[256*C], b2[C].
 * Input records are 64 bytes (8x8, row-major); output record is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 || hd[3] != 0 ||
        nw != 16 + 4L * ((long)F * 9 + F + 256L * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(hd + 4), *b1 = W1 + (long)F * 9;
    const float *W2 = b1 + F, *b2 = W2 + 256L * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *a = malloc(sizeof(float) * F * 64);
    float *flat = malloc(sizeof(float) * 256);
    float *s = malloc(sizeof(float) * C);
    unsigned char img[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(img, xi, 64);
        /* conv 3x3, zero padding 1, ReLU */
        for (int f = 0; f < F; f++) {
            const float *wf = W1 + (long)f * 9;
            for (int y = 0; y < 8; y++) {
                for (int xx = 0; xx < 8; xx++) {
                    float acc = b1[f];
                    for (int ky = 0; ky < 3; ky++) {
                        int yy = y + ky - 1;
                        if (yy < 0 || yy > 7) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int x2 = xx + kx - 1;
                            if (x2 < 0 || x2 > 7) continue;
                            acc += img[yy * 8 + x2] * wf[ky * 3 + kx];
                        }
                    }
                    a[f * 64 + y * 8 + xx] = acc > 0.0f ? acc : 0.0f;
                }
            }
        }
        /* 2x2 max-pool */
        for (int f = 0; f < F; f++)
            for (int py = 0; py < 4; py++)
                for (int px = 0; px < 4; px++) {
                    float m = a[f * 64 + (2 * py) * 8 + 2 * px];
                    float v;
                    v = a[f * 64 + (2 * py) * 8 + 2 * px + 1]; if (v > m) m = v;
                    v = a[f * 64 + (2 * py + 1) * 8 + 2 * px]; if (v > m) m = v;
                    v = a[f * 64 + (2 * py + 1) * 8 + 2 * px + 1]; if (v > m) m = v;
                    flat[f * 16 + py * 4 + px] = m;
                }
        /* linear classifier */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            const float *wc = W2 + (long)c;
            for (int j = 0; j < 256; j++) acc += flat[j] * wc[(long)j * C];
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```