```hypothesis
Family: label-cnn — a small convolutional network for 8x8 digits (3x3 conv, 16 channels, stride 2 on a zero-padded image, ReLU, single dense layer), trained with Adam in numpy.
Why here: digits are translation-tolerant strokes; weight sharing gives far more effective training signal per parameter than a dense first layer, so it should beat label-gbdt (0.9791) and label-mlp16 (0.9770) at similar cost. The conv layer is linear in each byte, so it exports losslessly into the same per-byte table format (T[d][256][W], then one ReLU layer): inference is 64 table lookups into a 256-wide hidden layer, same Ir/item class as mlp16 (~9k), far below gbdt's 42k. Failure mode: if weight sharing on 8x8 inputs adds nothing over a dense first layer, dev accuracy will sit at or below mlp16's 0.9770; then the hypothesis is wrong.
Settings (channels, lr, epochs) were picked on the card's tuning split (last 20% of train.in), then retrained on all of train.
```
```python
"""label-cnn: 3x3 conv (CH=16 channels, stride 2, zero-pad 1) + ReLU + dense for 8x8 byte images.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
The conv layer is linear in each input byte, so it exports losslessly as per-byte lookup tables
(int32 magic 0x54424C31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]) — same format
as the table family, so inference is 64 lookups into a 256-unit hidden layer plus one dense layer."""
import json, math, struct, sys

import numpy as np

CH, D, IMG = 16, 64, 8          # conv channels, input bytes, image side
NPOS = 16                       # 4x4 conv output positions (stride 2 on 10x10 padded)
H = NPOS * CH                   # hidden units after ReLU = 256
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 2e-3, 1e-4, 64, 700000, 300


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
    assert d == D
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    # Patches: zero-pad 8x8 to 10x10, scale counts to 0..1, take 16 windows of 3x3.
    pad = np.zeros((n, IMG + 2, IMG + 2), np.float32)
    pad[:, 1:9, 1:9] = X.reshape(n, IMG, IMG) / 16.0
    P = np.zeros((n, NPOS, 9), np.float32)
    for p in range(NPOS):
        py, px = divmod(p, 4)
        P[:, p, :] = pad[:, 2 * py:2 * py + 3, 2 * px:2 * px + 3].reshape(n, 9)

    # mask[j,p,k] = 1 iff byte j is patch element k of conv window p (used for export only).
    mask = np.zeros((D, NPOS, 9))
    for j in range(D):
        R, Cc = j // IMG + 1, j % IMG + 1
        for p in range(NPOS):
            py, px = divmod(p, 4)
            r0, c0 = 2 * py, 2 * px
            if r0 <= R <= r0 + 2 and c0 <= Cc <= c0 + 2:
                mask[j, p, (R - r0) * 3 + (Cc - c0)] = 1.0

    Wc = (rng.normal(0, math.sqrt(2.0 / 9), (9, CH))).astype(np.float32)
    bc = np.zeros(CH, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Wc, bc, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        Pp = np.exp(S)
        Pp /= Pp.sum(axis=1, keepdims=True)
        Pp[np.arange(len(yy)), yy] -= 1.0
        return (Pp / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Pb, yy = P[idx], y[idx]
            A = (Pb @ Wc + bc).reshape(len(idx), H)      # unit = p*CH + ch
            h = np.maximum(A, 0)
            g = sg(h @ W2 + b2, yy)
            g2 = g @ W2.T
            da = (g2 * (A > 0)).reshape(len(idx), NPOS, CH)
            gh = (g @ W2.T) * (A > 0)                    # unused; kept simple
            grads = [np.einsum("npk,npc->kc", Pb, da).astype(np.float32) + L2 * Wc,
                     da.sum(axis=(0, 1)),
                     h.T @ g + L2 * W2,
                     g.sum(0)]
            t += 1
            for i, (p_, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p_ -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: per-byte table rows are (v/16) * sum of kernel weights touching byte j.
    Tc = np.einsum("jpk,kc->jpc", mask, Wc).astype(np.float32)     # (64, NPOS, CH)
    Tflat = Tc.reshape(D, H)                                       # unit = p*CH + ch
    vv = (np.arange(256, dtype=np.float32) / 16.0)[:, None]
    T = (vv[None, :, :] * Tflat[:, None, :]).astype(np.float32)    # (64, 256, H)
    out = (struct.pack("<4i", 0x54424C31, D, H, C)
           + T.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: same table format as the table family (conv exported as per-byte tables).
 * ./infer weights.bin in.rec N — one output byte (argmax class, first max wins) per input record. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < H; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int w = 0; w < H; w++) acc[w] += t[w];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```