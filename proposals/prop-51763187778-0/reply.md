```hypothesis
Family: label-pair2 — a second-order additive table classifier (pairwise pixel-interaction logistic model).
Each class score is a sum of per-pixel singleton tables plus per-pair joint tables over the 128 pixel pairs
with the strongest chi-square association between joint value and class, trained by minibatch Adam softmax.
Why: optdigits digits are distinguished by joint ink patterns (strokes, holes), which a first-order additive
model (label-linear, 0.9613) cannot express; explicit pairwise tables capture exactly the interactions GBDT
exploits, but inference is pure table lookup (~2k adds/item vs gbdt's 41k Ir), so it should beat label-linear
by a wide margin, match or beat label-mlp16 at roughly half its cost, and possibly beat label-gbdt.
Falsification: if dev accuracy lands near label-linear (<=0.965) despite the pairs, pair interactions were
not the missing signal and the family does not earn its place; if accuracy is good but cost exceeds
label-mlp16's 8686 Ir/item, it is dominated on both axes.
```

```python
"""label-pair2: second-order additive table family for label tasks with fixed-size byte items.
Score(class c) = sum_j T1[j, x_j, c] + sum_{(j,k) in P} T2[p, x_j*17+x_k, c] + b[c], where P is the top-K
pixel pairs by chi-square(joint value, class) on the training data (ties broken by (j, k)). Trained with
minibatch Adam on softmax loss; unseen joint cells stay at 0. Deterministic: seed 1, single thread.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: int32 magic 0x32494150, d, C, K; K*(2) int32 pair indices; float32 T1[d*17][C];
float32 T2[K*289][C]; float32 b[C]. (17 = max pixel value + 1, 289 = 17*17 joint cells.)"""
import json, math, struct, sys

import numpy as np

K_PAIRS = 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.02, 3e-5, 64, 150000, 60
NV = 17  # pixel values are 0..16 (clamped)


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    X = np.minimum(X, NV - 1)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64) % 256
    n = len(y)

    # ---- pair selection: chi-square of joint (x_j, x_k) vs class, on all training data ----
    scores = []
    for j in range(d):
        for k in range(j + 1, d):
            v = X[:, j] * NV + X[:, k]
            cnt = np.bincount(v * C + y, minlength=NV * NV * C).reshape(NV * NV, C).astype(np.float64)
            row = cnt.sum(1, keepdims=True)
            col = cnt.sum(0, keepdims=True)
            tot = max(float(row.sum()), 1.0)
            E = (row @ col) / tot
            chi = float((((cnt - E) ** 2) / (E + 1e-9)).sum())
            scores.append((chi, j, k))
    scores.sort(key=lambda s: (-s[0], s[1], s[2]))
    K = min(K_PAIRS, len(scores))
    pairs = np.array([(s[1], s[2]) for s in scores[:K]], dtype=np.int64)
    jj, kk = pairs[:, 0], pairs[:, 1]
    cells = X[:, jj] * NV + X[:, kk]  # (n, K) joint-cell indices

    # ---- parameters ----
    T1 = np.zeros((d * NV, C), np.float32)
    T2 = np.zeros((K * NV * NV, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [T1, T2, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    fidx = np.arange(d)[None, :] * NV + X  # (n, d) singleton table indices
    pcol = np.broadcast_to(np.arange(K)[None, :], (n, K))
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / max(n, 1)))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            ci = cells[idx]                                   # (B, K)
            logits = T1[fidx[idx]].sum(1) + T2[pcol[idx], ci].sum(1) + b
            z = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(idx)), y[idx]] -= 1.0
            g = (P / len(idx)).astype(np.float32)             # (B, C)
            T1g = np.zeros_like(T1)
            T2g = np.zeros_like(T2)
            bg = g.sum(0)
            np.add.at(T1g, fidx[idx], g[:, None, :])
            np.add.at(T2g, (pcol[idx], ci), g[:, None, :])
            grads = [T1g + L2 * T1, T2g + L2 * T2, bg]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x32494150, d, C, K)
    out += pairs.astype("<i4").tobytes()
    out += T1.astype("<f4").tobytes() + T2.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pair2 inference: ./infer weights.bin in.rec N
 * Score(c) = sum_j T1[j*17+x_j][c] + sum_p T2[p*289 + x_j*17+x_k][c] + b[c]; argmax, first max wins.
 * Weights: int32 magic 0x32494150, d, C, K; K*2 int32 pairs; float32 T1[d*17][C]; T2[K*289][C]; b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NV 17
#define NC (NV * NV)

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
    if (nw < 16 || hd[0] != 0x32494150) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d < 1 || d > 4096 || C < 1 || C > 256 || K < 0 || K > 100000) { fprintf(stderr, "bad header\n"); return 3; }
    long want = 16L + 8L * K + 4L * ((long)d * NV * C + (long)K * NC * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pr = hd + 4;
    const float *T1 = (const float *)(pr + 2L * K);
    const float *T2 = T1 + (long)d * NV * C;
    const float *b = T2 + (long)K * NC * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j]; if (v >= NV) v = NV - 1;
            const float *t = T1 + ((long)j * NV + v) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        for (int p = 0; p < K; p++) {
            int a = xi[pr[2L * p]];     if (a >= NV) a = NV - 1;
            int bb = xi[pr[2L * p + 1]]; if (bb >= NV) bb = NV - 1;
            const float *t = T2 + ((long)p * NC + a * NV + bb) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```