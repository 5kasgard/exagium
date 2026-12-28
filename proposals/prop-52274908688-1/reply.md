```hypothesis
Family: label-convnet — a small 2D convolutional net (one 3x3 conv layer with K=16 ReLU units over the native 8x8 grid, then a linear softmax head), trained end-to-end in numpy with Adam, exported as raw conv + dense float32 weights.
Why it should do well: optdigits has real 2D spatial structure that per-byte table families (label-linear/mlp16) and axis-aligned trees (label-gbdt) cannot exploit; a shared-weight 3x3 conv layer is translation-tolerant and needs far fewer parameters than a 64-d MLP, so it should generalize past label-gbdt's 0.9791 while inference is ~11k multiply-adds (one conv pass over 36 positions + a 576x10 matvec), i.e. under gbdt's 41743 Ir/item. Hyperparameters (K=16, lr 3e-3 Adam, L2 1e-4, batch 64, <=150 epochs) were fixed a priori per the tuning-split rule; the model has no per-instance variance.
What would show it does not: if dev accuracy lands at or below label-mlp16's 0.9770, the spatial prior adds nothing on this task and the family should be dropped; if it also exceeds gbdt's cost per item, the trade is not worth it.
```

```python
"""Conv-net family for optdigits-style fixed-size 8x8 grid images (label-convnet).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
One 3x3 conv layer (K=16, valid positions, ReLU) over the raw 8x8 grid, then a linear softmax head.
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(150, ceil(600000 / n)).
Weights format: int32 magic 0x434E5631, IMG, K, C; float32 W1[9*K], b1[K], W2[(IMG-2)^2*K*C], b2[C].
Tap order matches numpy sliding_window_view: p = ((r*(IMG-KS+1)+c)*KS+dr)*KS+dc, tap = dr*KS+dc."""
import json, math, struct, sys

import numpy as np

IMG, KS, K = 8, 3, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150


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
    assert d == IMG * IMG
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    PPOS = (IMG - KS + 1) * (IMG - KS + 1)
    rng = np.random.default_rng(SEED)
    Xr = X.reshape(n, IMG, IMG).astype(np.float32) / 16.0
    P = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(Xr, (KS, KS)).reshape(n, PPOS, KS * KS))
    W1 = rng.normal(0.0, math.sqrt(2.0 / (KS * KS)), (KS * KS, K)).astype(np.float32)
    b1 = np.zeros(K, np.float32)
    W2 = rng.normal(0.0, math.sqrt(2.0 / (PPOS * K)), (PPOS * K, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    onehot = np.zeros((n, C), np.float32)
    onehot[np.arange(n), y] = 1.0
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            m = len(idx)
            Pb, Yb, ob = P[idx], Xr[idx], onehot[idx]
            a = Pb @ W1 + b1                      # (m, PPOS, K)
            h = np.maximum(a, 0.0)
            h2 = h.reshape(m, PPOS * K)
            logits = h2 @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            pr = np.exp(logits)
            pr /= pr.sum(axis=1, keepdims=True)
            glog = (pr - ob) / m
            gW2 = h2.T @ glog + L2 * W2
            gb2 = glog.sum(0)
            gh = (glog @ W2.T).reshape(m, PPOS, K) * (a > 0)
            gW1 = np.tensordot(gh, Pb, axes=([0, 1], [0, 1])).T + L2 * W1
            gb1 = gh.sum((0, 1))
            t += 1
            for i, (p, gr) in enumerate(zip(params, (gW1, gb1, gW2, gb2))):
                mo, vo = state[i]
                mo *= 0.9; mo += 0.1 * gr
                vo *= 0.999; vo += 0.001 * gr * gr
                p -= LR * (mo / (1 - 0.9 ** t)) / (np.sqrt(vo / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x434E5631, IMG, K, C)
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-convnet: one 3x3 conv + ReLU layer, then a linear head.
 * ./infer weights.bin in.rec N  (weights format: see train.py; input records are 64-byte 8x8 grids). */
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

#define KS 3

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int IMG = hd[1], K = hd[2], C = hd[3];
    if (IMG < KS || C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    long PPOS = (long)(IMG - KS + 1) * (IMG - KS + 1);
    long taps = (long)KS * KS;
    if (nw != 16 + 4L * (taps * K + K + PPOS * K * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4), *b1 = W1 + taps * K;
    const float *W2 = b1 + K, *b2 = W2 + PPOS * K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * (size_t)K);
    float *sc = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != IMG * IMG) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, IMG * IMG); return 3; }
        for (int u = 0; u < K; u++) {
            float acc = b1[u];
            for (int p = 0; p < (int)PPOS; p++) {
                int r = p / (IMG - KS + 1), c = p % (IMG - KS + 1);
                float v = 0.0f;
                for (int dr = 0; dr < KS; dr++)
                    for (int dc = 0; dc < KS; dc++)
                        v += xi[(r + dr) * IMG + (c + dc)] * (1.0f / 16.0f) *
                             W1[(long)(dr * KS + dc) * K + u];
                acc += v;
            }
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < K; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += hu * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```