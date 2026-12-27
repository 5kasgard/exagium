```hypothesis
Family: label-ens-mlp — a small deterministic ensemble of K=3 ReLU MLPs (H=48 hidden units each) trained on the same z-scored pixel encoding with different fixed seeds, whose logits are summed at inference. Ensembles reduce variance of the decision boundary; single small MLPs on optdigits already reach ~0.977-0.986 and their errors are largely seed-specific, so averaging should push above label-gbdt's 0.9791 while staying cheap (3 x (64*48 + 48*10) multiply-adds per item, well under gbdt's 41743 Ir/item). Inference is pure table lookups + dot products in the same spirit as label-linear. Falsification: if dev accuracy of the ensemble does not exceed the best single MLP (~0.986) or beats 0.9791, seed-averaging adds nothing here and the family fails.
```
```python
"""label-ens-mlp: deterministic ensemble of K small ReLU MLPs for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (seeded, single thread)
Encoding: per-byte z-score for ordinal types, one-hot for categorical. K independent MLPs (seeds SEED+i)
are trained with Adam (lr 3e-3, L2 1e-4, batch 64); inference sums their logits.
Weights format: int32 magic 0x454E5331, d, K, H, C; then per model: float32 T[d][256][H], b1[H],
W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

K, H = 3, 48
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 900000, 120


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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    nfeat = Z.shape[1]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    out = struct.pack("<5i", 0x454E5331, d, K, H, C)
    for m in range(K):
        rng = np.random.default_rng(SEED + m)
        W1 = (rng.uniform(-1, 1, (nfeat, H)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(epochs):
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

                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    mmt, v = state[i]
                    mmt *= 0.9
                    mmt += 0.1 * gr
                    v *= 0.999
                    v += 0.001 * gr * gr
                    p -= LR * (mmt / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        T = np.empty((d, 256, H), np.float32)
        off = 0
        for j, E in enumerate(enc):
            T[j] = E.astype(np.float32) @ W1[off:off + E.shape[1]]
            off += E.shape[1]
        out += T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-ens-mlp inference: ./infer weights.bin in.rec N
 * Sums logits over K MLPs; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x454E5331, d, K, H, C; per model float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d < 1 || K < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * K * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C), *tot = malloc(sizeof(float) * C);
    long msz = 4L * ((long)d * 256 * H + H + (long)H * C + C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) tot[c] = 0.0f;
        for (int m = 0; m < K; m++) {
            const float *T = (const float *)((unsigned char *)hd + 20 + (long)m * msz);
            const float *b1 = T + (long)d * 256 * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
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
            for (int c = 0; c < C; c++) tot[c] += s[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (tot[c] > tot[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```