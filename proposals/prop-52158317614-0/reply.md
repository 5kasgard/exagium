```hypothesis
Family: label-ensmlp — a bagged ensemble of small ReLU MLPs (bootstrap-resampled training sets, distinct seeds), exported in the same per-byte lookup-table format as label-linear/label-mlp16 so inference is pure table adds: all members' hidden units are concatenated (Htot = M*H), their logits sum in infer.c (geometric-mean-of-softmax ensemble).
Why: optdigits dev oracle shows complementary failures between members (mlp2l 0.9864 + gbdt unique wins), so averaging decorrelated low-bias MLPs should exceed a single MLP (0.977) and the noisier GBDT (0.9791) while keeping inference cheap (W≈64–128 table adds/item, near label-mlp16's 8.7k Ir/item).
M and H are tuned only on the tuning split (last 20% of train.in), then all members are retrained on all of train with fixed seeds; two runs give byte-identical weights.
Falsification: if tuning-split accuracy of the best ensemble does not beat a single member, or dev accuracy lands at/below 0.9791 at similar ns/item, the bagging assumption is wrong for this dataset and the family should be dropped.
```

```python
"""Bagged ensemble of small ReLU MLPs (label-ensmlp) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: fixed seeds, single thread)
Each member is a bootstrap-resample-trained MLP (H ReLU units, Adam lr 3e-3, L2 1e-4, batch 64,
epochs min(100, ceil(600000/n))), identical recipe to label-linear. Members' per-byte first-layer
tables are concatenated (Htot = M*H) and their logits summed at inference (logit ensembling).
M and H are chosen on the tuning split only (last 20% of train.in in file order), then all members
are retrained on all of train. Weights: int32 magic 0x454E5331, d, Htot, C; float32 T[d][256][Htot],
b1[Htot], W2[Htot][C], b2[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x454E5331
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GRID_M, GRID_H = (4, 8), (8, 16)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, types):
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return enc, Z


def train_member(Z, y, H, C, rng):
    n, k = Z.shape
    boot = rng.integers(0, n, n)
    Zb, yb = Z[boot], y[boot]
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zb[idx], yb[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W1, b1, W2, b2


def logits(Z, W1, b1, W2, b2):
    h = np.maximum(Z @ W1 + b1, 0)
    return h @ W2 + b2


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    enc, Z = encode(X, card["input"]["types"])
    n = len(Z)
    split = (4 * n) // 5  # tuning split: last 20% in file order

    best, best_cfg = -1.0, None
    for M in GRID_M:
        for H in GRID_H:
            rng = np.random.default_rng(SEED)
            S = np.zeros((len(Z) - split, C), np.float64)
            for _ in range(M):
                p = train_member(Z[:split], y[:split], H, C, rng)
                S += logits(Z[split:], *p)
            acc = float((S.argmax(1) == y[split:]).mean())
            cost = M * H
            if acc > best + 1e-12 or (abs(acc - best) <= 1e-12 and (best_cfg is None or cost < best_cfg[0] * best_cfg[1])):
                best, best_cfg = acc, (M, H)
    M, H = best_cfg

    rng = np.random.default_rng(SEED)
    W1s, b1s, W2s, b2s = [], [], [], []
    for _ in range(M):
        p = train_member(Z, y, H, C, rng)
        W1s.append(p[0]); b1s.append(p[1]); W2s.append(p[2]); b2s.append(p[3])
    Htot = M * H
    W1 = np.concatenate(W1s, axis=1); b1 = np.concatenate(b1s)
    W2 = np.concatenate(W2s, axis=0); b2 = np.sum(b2s, axis=0)
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)); off += E.shape[1]
    out = (struct.pack("<4i", MAGIC, X.shape[1], Htot, C)
           + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ensmlp: bagged ReLU-MLP ensemble as concatenated per-byte tables; logits of all members sum.
 * ./infer weights.bin in.rec N  — reads N records (4-byte LE length + d bytes), writes N one-byte class labels.
 * Format: int32 magic 0x454E5331, d, Htot, C; float32 T[d][256][Htot], b1[Htot], W2[Htot][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x454E5331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1 || d < 1 ||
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
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float a = acc[h] > 0.0f ? acc[h] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += a * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```