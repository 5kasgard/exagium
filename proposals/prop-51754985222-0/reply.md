```hypothesis
Family: label-subspace-bag — a bagged ensemble of small table-MLPs (random-subspace ensemble). Each member is a one-hidden-layer ReLU net (H=32) trained on a fixed random subset (~75%) of the 64 pixels, seeded deterministically; the ensemble averages the members' class logits. Why it should do well: single small MLPs already reach 0.977 (mlp16) and 0.986 (mlp2l) on this task, and optdigits errors are diverse across members (oracle-of-parts is 0.9927), so decorrelated low-cost members averaged should beat label-gbdt's 0.9791. Inference stays cheap: each member is the same per-byte lookup-table structure (64*32 adds + 32*10 MACs), so ~9 members cost ~40k instr/item, matching gbdt's budget. Failure evidence: if dev accuracy stays below label-gbdt (0.9791) or exceeds its ns/item substantially without an accuracy gain, the family does not pay for itself; if members collapse to identical errors, bagging adds cost without accuracy.
```

```python
"""label-subspace-bag: bagged random-subspace table-MLPs for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each of E members is a one-hidden-layer ReLU net on a fixed random ~75% subset of the input bytes
(ordinal z-score encoding by card types); class logits are averaged over members at inference.
Weights: int32 magic 0x53424731, d, E, H, C; then per member: float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, os, struct, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

E, H = 9, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, FRAC = 1, 3e-3, 1e-4, 64, 600000, 100, 0.75


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_member(Z, y, C, k, keep, rng):
    W1 = np.zeros((k, H), np.float32)
    kk = len(keep)
    W1[keep] = (rng.uniform(-1, 1, (kk, H)) * math.sqrt(6.0 / kk)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Z.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx][:, keep], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            a = z @ W1[keep] + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            gz = np.zeros((k, H), np.float32)
            gz[keep] = z.T @ gh + L2 * W1[keep]
            grads = [gz, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W1, b1, W2, b2


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    # ordinal z-score encoding (card types are all ordinal here)
    cols = []
    for j, ty in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        cols.append(((v - mu) / sd))
    Z = np.stack(cols, axis=1).astype(np.float32)
    k = d
    rng = np.random.default_rng(SEED)
    out = struct.pack("<5i", 0x53424731, d, E, H, C)
    for e in range(E):
        keep = np.sort(rng.permutation(k)[:max(1, int(round(FRAC * k)))])
        W1, b1, W2, b2 = train_member(Z, y, C, k, keep, rng)
        T = np.zeros((d, 256, H), np.float32)
        for j in range(d):
            # T[j][v][h] = W1[j, h] * z_j(v); z_j(v) = (v - mu_j) / sd_j
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            T[j] = W1[j][None, :] * (((np.arange(256) - mu) / sd)[:, None]).astype(np.float32)
        out += T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-subspace-bag inference: ./infer weights.bin in.rec N
 * Header: int32 magic 0x53424731, d, E, H, C; then per member: float32 T[d][256][H], b1[H], W2[H][C], b2[C].
 * For each record: hidden preactivation from per-byte tables, ReLU, class logits; average over members; argmax. */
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
    if (nw < 20 || hd[0] != 0x53424731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d < 1 || E < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 20 + (long)E * 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *M = (const float *)(hd + 5);
    long stride = (long)d * 256 * H + H + (long)H * C + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    float *tot = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) tot[c] = 0.0f;
        for (int e = 0; e < E; e++) {
            const float *T = M + (long)e * stride;
            const float *b1 = T + (long)d * 256 * H;
            const float *W2 = b1 + H;
            const float *b2 = W2 + (long)H * C;
            for (int h = 0; h < H; h++) acc[h] = b1[h];
            for (int j = 0; j < d; j++) {
                const float *t = T + ((long)j * 256 + xi[j]) * H;
                for (int h = 0; h < H; h++) acc[h] += t[h];
            }
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                if (h > 0.0f)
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