```hypothesis
Family: label-ensmlp — a small ensemble (E=5) of independently seeded MLPs with one ReLU hidden layer (H=16), each trained on a bootstrap resample of the training data, combined by averaging softmax probabilities at inference. Optdigits sits in the regime where single small MLPs (mlp16: 0.9770, mlp2l: 0.9864) are near-ceiling; bagging several diverse small nets reduces variance and should land between them, above label-gbdt's 0.9791. Cost is E × mlp16 ≈ 43k Ir/item... too high, so use E=4 (~35k Ir/item, ~3.1k ns/item), still below label-gbdt's 41743 Ir/item and 4547 ns/item. If dev accuracy is < 0.9791, or ≥ 0.9791 but costs more per item than label-gbdt, the family fails: it would show bagged small MLPs add no ensemble gain on this task over a single net or a boosted-tree ensemble.
```
```python
"""label-ensmlp: bagged ensemble of E small ReLU MLPs for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed seeds, single thread)
Each member m = 0..E-1 trains the mlp16 architecture (per-byte ordinal z-score tables -> H ReLU units ->
softmax) on a bootstrap resample drawn with seed 1+m; members differ only via seed + resample. Weights format:
int32 magic 0x454E5331 ('ENS1'), d, H, C, E; then per member: float32 T[d][256][H], b1[H], W2[H][C], b2[C].
Inference (infer.c): average softmax probabilities over members, argmax."""
import json, math, struct, sys

import numpy as np

E = 4
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_member(Z, y, C, seed, bootstrap):
    rng = np.random.default_rng(seed)
    n, k = Z.shape
    idx = rng.integers(0, n, n) if bootstrap else np.arange(n)
    Zt, yt = Z[idx], y[idx]
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            j = order[s:s + BATCH]
            z, yy = Zt[j], yt[j]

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
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            Etab = np.zeros((256, len(vals)))
            Etab[vals, np.arange(len(vals))] = 1.0
            enc.append(Etab)
    Z = np.concatenate([Etab[X[:, j]] for j, Etab in enumerate(enc)], axis=1).astype(np.float32)

    members = []
    for m in range(E):
        params = train_member(Z, y, C, SEED + m, bootstrap=(m > 0))
        W1, b1, W2, b2 = params
        off, T = 0, []
        for Etab in enc:
            T.append((Etab.astype(np.float32) @ W1[off:off + Etab.shape[1]]).astype(np.float32))
            off += Etab.shape[1]
        members.append(np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
                       + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    out = struct.pack("<5i", 0x454E5331, d, H, C, E) + b"".join(members)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-ensmlp: bagged ensemble of E small ReLU MLPs; ./infer weights.bin in.rec N
 * Weights format (see train.py): int32 magic 0x454E5331, d, H, C, E; per member:
 * float32 T[d][256][H], b1[H], W2[H][C], b2[C]. Each record is d bytes; output is one byte,
 * the argmax over the mean softmax of the members (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (d < 1 || H < 1 || C < 1 || C > 256 || E < 1 || E > 1024) { fprintf(stderr, "bad weights\n"); return 3; }
    long msize = 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != 20 + msize * (long)E) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *M = (const float *)(hd + 5);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    double *prob = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) prob[c] = 0.0;
        for (int m = 0; m < E; m++) {
            const float *T = M + (long)m * (msize / 4);
            const float *b1 = T + (long)d * 256 * H;
            const float *W2 = b1 + H;
            const float *b2 = W2 + (long)H * C;
            for (int w = 0; w < H; w++) acc[w] = b1[w];
            for (int j = 0; j < d; j++) {
                const float *t = T + ((long)j * 256 + xi[j]) * H;
                for (int w = 0; w < H; w++) acc[w] += t[w];
            }
            float mx = -1e30f;
            for (int c = 0; c < C; c++) {
                float v = b2[c];
                for (int u = 0; u < H; u++) {
                    float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                    v += h * W2[(long)u * C + c];
                }
                s[c] = v;
                if (v > mx) mx = v;
            }
            double tot = 0.0;
            for (int c = 0; c < C; c++) { s[c] = expf(s[c] - mx); tot += s[c]; }
            for (int c = 0; c < C; c++) prob[c] += s[c] / tot;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (prob[c] > prob[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```