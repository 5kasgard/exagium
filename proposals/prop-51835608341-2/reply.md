```hypothesis
Family: label-ens-mlp — an ensemble of small table-encoded ReLU MLPs ("ensemble of distilled-style MLP tables").
Each member is trained on a seeded bootstrap resample of train plus deterministic one-pixel-shift augmentations
(all four directions), with different seeds/init; weights.bin stores per-member byte lookup tables T[d][256][H]
and hidden-to-logit matrices, so inference is the same cheap table-lookup path as label-linear but repeated E times,
summing logits. Optdigits is shift-sensitive; shift augmentation has historically pushed single MLPs past 0.98,
and averaging E decorrelated members (bootstrap + seeds) should reduce variance enough to beat label-gbdt
(0.9791) at a per-item cost near label-mlp16's 8.7k Ir. Falsification: if dev accuracy of the ensemble does not
exceed 0.9791, or matches label-mlp16 accuracy without clearly better accuracy, the family adds nothing.
```

```python
"""label-ens-mlp: ensemble of table-encoded ReLU MLPs for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-locked, single thread)
Each member m = 0..E-1 trains (Adam, cross-entropy) on a bootstrap resample of train plus deterministic
one-pixel shifts (up/down/left/right, wrap-in-zeros) of that resample; seeds differ per member.
Ordinal bytes are z-scored over all of train and folded into per-byte float32 lookup tables.
Weights format: int32 magic 0x4D454C31, d, E, H, C; then for each member: float32 T[d][256][H],
b1[H], W2[H][C], b2[C]. Inference sums logits over members, argmax (first max wins)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json, math, struct, sys
import numpy as np

E, H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 5, 32, 1, 3e-3, 1e-4, 64, 900000, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def shifts(X, d):
    """Deterministic one-pixel shifts of every row (8x8 images, row-major d=64)."""
    side = int(round(math.sqrt(d)))
    if side * side != d:
        return X
    M = X.reshape(-1, side, side)
    outs = [X]
    z = np.zeros_like(M)
    for ax, s in ((1, 1), (1, -1), (2, 1), (2, -1)):
        S = np.zeros_like(M)
        if ax == 1 and s == 1:  S[:, 1:, :] = M[:, :-1, :]
        if ax == 1 and s == -1: S[:, :-1, :] = M[:, 1:, :]
        if ax == 2 and s == 1:  S[:, :, 1:] = M[:, :, :-1]
        if ax == 2 and s == -1: S[:, :, :-1] = M[:, :, 1:]
        outs.append(S.reshape(-1, d))
    return np.concatenate(outs, axis=0)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert X.shape[0] == y.shape[0]

    # shared ordinal encoding tables (z-score over all of train)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), (v.std() or 1.0)
        enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
    Zall = np.stack(enc, axis=0)  # [d][256]

    out = struct.pack("<4i", 0x4D454C31, d, E, H, C)
    for m in range(E):
        rng = np.random.default_rng(SEED + 1000 * m + 7)
        idx = rng.integers(0, n, n)
        Xb = np.concatenate([X[idx], X[idx]], axis=0)
        yb = np.concatenate([y[idx], y[idx]], axis=0)
        Xb = shifts(Xb, d)          # x1 original + 4 shifted copies
        yb = np.tile(yb, 5)
        Z = np.empty((Xb.shape[0], d), np.float32)
        for j in range(d):
            Z[:, j] = enc[j][Xb[:, j]]

        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
        t = 0
        nn = Xb.shape[0]
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / nn))):
            order = rng.permutation(nn)
            for s0 in range(0, nn, BATCH):
                ii = order[s0:s0 + BATCH]
                z, yy = Z[ii], yb[ii]
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                S = h @ W2 + b2
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip((W1, b1, W2, b2), grads)):
                    mm, vv = state[i]
                    mm *= 0.9; mm += 0.1 * gr
                    vv *= 0.999; vv += 0.001 * gr * gr
                    p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)

        T = np.empty((d, 256, H), np.float32)
        for j in range(d):
            T[j] = Zall[j][:, None] * W1[j][None, :]
        out += T.tobytes() + b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ens-mlp: sum logits of E table-encoded ReLU MLPs. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x4D454C31, d, E, H, C; per member: float32 T[d][256][H], b1[H], W2[H][C], b2[C].
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x4D454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (E < 1 || E > 1024 || H < 1 || H > 4096 || C < 1 || C > 256 || d < 1 || d > 65536) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long per = 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != 20 + per * E) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int m = 0; m < E; m++) {
            const float *T  = (const float *)(hd + 5) + (long)m * (per / 4);
            const float *b1 = T + (long)d * 256 * H;
            const float *W2 = b1 + H;
            const float *b2 = W2 + (long)H * C;
            for (int w = 0; w < H; w++) acc[w] = b1[w];
            for (int j = 0; j < d; j++) {
                const float *t = T + ((long)j * 256 + xi[j]) * H;
                for (int w = 0; w < H; w++) acc[w] += t[w];
            }
            for (int c = 0; c < C; c++) s[c] += b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                if (h == 0.0f) continue;
                const float *w2 = W2 + (long)u * C;
                for (int c = 0; c < C; c++) s[c] += h * w2[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```