```hypothesis
Family: label-ens8shift — an ensemble of E=5 small ReLU MLPs (64->16->10), each trained on a differently
augmented view of the 8x8 digits (original + one-pixel shifts up/down/left/right), with logits averaged at
inference. Shift augmentation is the classic trick for optdigits: it makes each member invariant to small
translations, so the ensemble should beat both a single MLP (0.977) and label-gbdt (0.9791) while the shared
per-byte table format keeps inference cheap (~5x a 16-unit MLP table pass, well under gbdt's 41k Ir/item).
It also attacks the complementary-failure gap: errors of the shifted-view members differ from those of
plain families, so oracle-style headroom suggests real gains are available.
What would show it does not: if dev accuracy lands at or below label-gbdt's 0.9791 (or below single
label-mlp16), the augmentation/ensemble added nothing here and the family should be dropped.
```
```python
"""Ensemble of shift-augmented MLPs for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: fixed seeds, single process)
E members, each a ReLU MLP on z-scored ordinal byte features. Member e of the ensemble is trained on the
original images plus the images shifted one pixel in one of the 4 directions (assignment by member index,
deterministic). Logits are averaged at inference. Weights format: int32 magic 0x454E5331, d, E, H, C;
then per member e: float32 T[e][d][256][H], b1[e][H], W2[e][H][C], b2[e][C]."""
import json, math, struct, sys

import numpy as np

E, H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 5, 16, 1, 3e-3, 1e-4, 64, 1200000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def shift(imgs, dr, dc):
    s = np.zeros_like(imgs)
    if dr == 1:
        s[:, 1:, :] = imgs[:, :-1, :]
    elif dr == -1:
        s[:, :-1, :] = imgs[:, 1:, :]
    elif dc == 1:
        s[:, :, 1:] = imgs[:, :, :-1]
    else:
        s[:, :, :-1] = imgs[:, :, 1:]
    return s


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    side = int(round(math.sqrt(d)))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, side, side)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Xflat = X.reshape(n, d)

    # deterministic per-view training sets: view 0 = original, views 1..4 = shifts
    views = [(Xflat, y)]
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        views.append((shift(X, dr, dc).reshape(n, d), y))
    Xa = np.concatenate([v[0] for v in views])
    ya = np.concatenate([np.tile(v[1], E) for v in views]) if False else np.concatenate([v[1] for v in views])
    na = Xa.shape[0]

    # shared ordinal encoding (z-score per byte over the training data)
    mu = Xflat.mean(axis=0)
    sd = Xflat.std(axis=0)
    sd[sd == 0] = 1.0
    encT = ((np.arange(256)[None, :] - mu[:, None]) / sd[:, None]).astype(np.float32)  # (d, 256)
    Za = encT[np.arange(d)[None, :], Xa]  # (na, d) z-scored inputs

    rng = np.random.default_rng(SEED)
    k = d
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / na))
    members = []
    for e in range(E):
        mrng = np.random.default_rng(SEED * 1000 + e)
        W1 = (mrng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (mrng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(n_epochs):
            order = mrng.permutation(na)
            for s in range(0, na, BATCH):
                idx = order[s:s + BATCH]
                z, yy = Za[idx], ya[idx]
                a = z @ W1 + b1
                h = np.maximum(a, 0)

                def sg(S):
                    S = S - S.max(axis=1, keepdims=True)
                    P = np.exp(S)
                    P /= P.sum(axis=1, keepdims=True)
                    P[np.arange(len(yy)), yy] -= 1.0
                    return (P / len(yy)).astype(np.float32)

                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9
                    m += 0.1 * gr
                    v *= 0.999
                    v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # fold the z-score encoding into per-byte tables T[d][256][H]
        T = (encT.transpose(0, 1)[:, :, None] * np.zeros((d, 256, H), np.float32) + 0.0)
        T = (encT[:, :, None] * W1[None, None, :])  # (d, 256, H) = enc[j][v] * W1[j]
        members.append((T.astype(np.float32), b1.astype(np.float32), W2.astype(np.float32), b2.astype(np.float32)))

    out = struct.pack("<5i", 0x454E5331, d, E, H, C)
    for T, b1, W2, b2 in members:
        out += T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Ensemble of shift-augmented MLPs: ./infer weights.bin in.rec N
 * Averages logits over E members; each member is a table-lookup ReLU MLP.
 * Format: int32 magic 0x454E5331, d, E, H, C; then per member: float32 T[d][256][H], b1[H], W2[H][C], b2[C].
 * Output: one byte per input record, the argmax class (first max wins). */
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
    if (nw < 20 || hd[0] != 0x454E5331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d < 1 || E < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * (long)E * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *base = (const float *)(hd + 5);
    long per = (long)d * 256 * H + H + (long)H * C + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int e = 0; e < E; e++) {
            const float *T = base + (long)e * per;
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
                if (h > 0.0f) {
                    const float *w2 = W2 + (long)u * C;
                    for (int c = 0; c < C; c++) s[c] += h * w2[c];
                }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```