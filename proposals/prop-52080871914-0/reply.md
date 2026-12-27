```hypothesis
Family: label-rff — Random Fourier Features (RBF kernel approximation) + multinomial logistic regression, exported as per-byte lookup tables.
Why: kernel methods are the strongest family on this task (krr hit 0.9916, poly 0.9895), but they are expensive at inference. RFF gives a near-kernel model whose inference is 64 table lookups + adds per feature, a cosine per feature, and a W×C dot — much cheaper than kernel expansion at predict time. Concatenating the raw (scaled) pixels keeps a linear path so easy digits stay cheap and correct.
Settings: sigma=4.0 on pixels scaled to 0..1 (digit ink differences live at a few-pixel scale), W=512 cosine features, Adam lr 3e-3, L2 1e-4, batch 64, like the working example. Deterministic seed 1.
Falsification: if dev accuracy lands near label-linear (~0.96) instead of ≥0.98, the RBF bandwidth/feature count is mismatched to this task and the family does not beat gbdt.
```
```python
"""label-rff: Random Fourier Features (Rahimi & Recht 2007) + multinomial logistic regression
for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: raw pixels scaled to 0..1, plus W = cos(x @ R + b) with R ~ N(0, 1/sigma^2) per pixel,
b ~ U(0, 2*pi); this approximates the RBF kernel exp(-||x-y||^2 / (2 sigma^2)). Trained with Adam
lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x52464631, d, W, C; then float32 T[d][256][W] (per-pixel-value
contribution to the cosine pre-activations, already scaled by v/16), b[W]; float32 Tlin[d][256][C]
(per-pixel-value contribution to the linear logits), bl[C]; float32 Wr[W][C]."""
import json, math, struct, sys

import numpy as np

SEED, W, SIGMA, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 512, 4.0, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x52464631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float32) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    R = (rng.normal(0.0, 1.0 / SIGMA, (d, W)) / math.sqrt(1.0)).astype(np.float32)
    bb = rng.uniform(0.0, 2.0 * math.pi, W).astype(np.float32)
    Z = np.concatenate([X, np.cos(X @ R + bb[None, :])], axis=1).astype(np.float32)
    k = Z.shape[1]
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    state = [(np.zeros_like(W1), np.zeros_like(W1)), (np.zeros_like(b1), np.zeros_like(b1))]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W1 + b1[None, :])
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip([W1, b1], grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    Wl, Wr = W1[:d], W1[d:]
    vals = (np.arange(256, dtype=np.float32) / 16.0)[:, None, None]
    T = (R[None, :, :] * vals).astype(np.float32).transpose(1, 0, 2)        # (d, 256, W)
    Tlin = (Wl[None, :, :] * vals).astype(np.float32).transpose(1, 0, 2)    # (d, 256, C)
    out = struct.pack("<4i", MAGIC, d, W, C)
    out += T.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    out += Tlin.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Features from per-byte lookup tables (no multiplies on the feature path): for each pixel j with
 * value v, add T[j][v][w] to acc[w] (cosine pre-activation) and Tlin[j][v][c] to lin[c] (linear
 * logits). Then h[w] = cosf(acc[w]), score[c] = lin[c] + sum_w h[w]*Wr[w][c]; argmax, first max wins.
 * Format: int32 magic 0x52464631, d, W, C; f32 T[d*256*W], b[W], Tlin[d*256*C], bl[C], Wr[W*C]. */
#include <math.h>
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], W = hd[2], C = hd[3];
    if (d < 1 || W < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * W + W + (long)d * 256 * C + C + (long)W * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * W;
    const float *Tlin = b + W;
    const float *bl = Tlin + (long)d * 256 * C;
    const float *Wr = bl + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *lin = malloc(sizeof(float) * C);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b[w];
        for (int c = 0; c < C; c++) lin[c] = bl[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *t = T + ((long)j * 256 + v) * W;
            const float *tl = Tlin + ((long)j * 256 + v) * C;
            for (int w = 0; w < W; w++) acc[w] += t[w];
            for (int c = 0; c < C; c++) lin[c] += tl[c];
        }
        for (int c = 0; c < C; c++) s[c] = lin[c];
        for (int w = 0; w < W; w++) {
            float h = cosf(acc[w]);
            const float *wr = Wr + (long)w * C;
            for (int c = 0; c < C; c++) s[c] += h * wr[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```