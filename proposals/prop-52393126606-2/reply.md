```hypothesis
Family: label-bagmlp — a bagged ensemble of narrow ReLU MLPs compiled into one wide table network.
Each of E members trains (with its own bootstrap resample and seed) on z-scored ordinal byte tables, exactly like
label-linear but with H hidden units; at export the per-byte hidden tables of all members are concatenated and the
second layers stacked, so inference is a single ReLU pass of width E*H (same cost shape as label-mlp16 but
~5x cheaper). Why it should do well: optdigits is near-separable with a small nonlinear net (label-mlp2l 0.9864);
averaging decorrelated bootstrap members cuts variance, which is what keeps single nets at ~0.977, and bagging
should land near or above label-gbdt (0.9791) at ~11k Ir/item, well under its 41743. What would show it does not:
if tuned dev accuracy stays at or below label-linear (0.9613) or bagging gains nothing over one member (ensemble
accuracy within noise of a single member), the variance-reduction hypothesis fails on this task.
```

```python
"""label-bagmlp: bagged ensemble of narrow ReLU MLPs for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each of E members is a per-byte-table ReLU net (H hidden units, ordinal z-score encoding) trained with Adam on a
bootstrap resample, seed = SEED + member. Hyperparameters (H, E) are chosen on the card's tuning split (last 20%
of train.in, file order), then members are retrained on all of train. Export: int32 magic 0x54424C31, d, H=E*H, C;
float32 T[d][256][E*H] (concatenated member tables), b1[E*H] (zeros); float32 W2[E*H][C], b2[C] (sum of member
biases), so infer is one wide-ReLU pass."""
import json, math, os, struct, sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GRID = [(16, 3), (16, 5), (32, 5)]  # (H per member, E members)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(card, X):
    enc = []
    for j, t in enumerate(card["input"]["types"]):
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


def train_member(Z, y, H, rng):
    n, k = Z.shape
    C = int(y.max()) + 1
    idx = rng.integers(0, n, n)  # bootstrap resample
    Zb, yb = Z[idx], y[idx]
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b1 = np.zeros(H, np.float32); b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            sel = order[s:s + BATCH]
            z, yy = Zb[sel], yb[sel]
            a = z @ W1 + b1; h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W1, b1, W2, b2


def member_tables(enc, W1):
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)); off += E.shape[1]
    return T


def predict(Ts, b1s, W2s, b2s, X, C, E, H):
    acc = np.zeros((len(X), H), np.float64)
    for e in range(E):
        a = np.zeros((len(X), H), np.float64)
        for j in range(len(Ts[e])):
            a += Ts[e][j][X[:, j]]
        h = np.maximum(a + b1s[e], 0)
        acc += h @ W2s[e] + b2s[e]
    return acc.argmax(axis=1)


def train_ensemble(enc, Z, y, X, C, H, E, rng):
    Ts, b1s, W2s, b2s = [], [], [], []
    for e in range(E):
        W1, b1, W2, b2 = train_member(Z, y, H, rng)
        Ts.append(member_tables(enc, W1)); b1s.append(b1); W2s.append(W2); b2s.append(b2)
    return Ts, b1s, W2s, b2s


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    rng = np.random.default_rng(SEED)
    enc, Z = encode(card, X)
    cut = (n * 4) // 5  # tuning split: last 20% of train.in, file order
    best, best_cfg, best_cost = -1.0, GRID[0], 1 << 30
    for H, E in GRID:
        Tr, b1, W2, b2 = train_ensemble(enc, Z[:cut], y[:cut], X[:cut], C, H, E, rng)
        acc = float((predict(Tr, b1, W2, b2, X[cut:], C, E, H) == y[cut:]).mean())
        cost = E * H
        if acc > best + 1e-12 or (abs(acc - best) <= 1e-12 and cost < best_cost):
            best, best_cfg, best_cost = acc, (H, E), cost
    H, E = best_cfg
    rng = np.random.default_rng(SEED)
    Ts, b1s, W2s, b2s = train_ensemble(enc, Z, y, X, C, H, E, rng)
    W = E * H
    T = np.concatenate(Ts, axis=2).astype("<f4")            # d x 256 x W
    b1 = np.concatenate(b1s).astype("<f4")
    W2 = np.concatenate(W2s, axis=0).astype("<f4")          # W x C
    b2 = np.sum(b2s, axis=0).astype("<f4")
    out = struct.pack("<4i", 0x54424C31, X.shape[1], W, C)
    out += T.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-bagmlp inference: ./infer weights.bin in.rec N
 * Same format as the table family with a wide ReLU layer (H = E*H_member): int32 magic 0x54424C31, d, H, C;
 * float32 T[d][256][H], b1[H], W2[H][C], b2[C]. Output: one byte per record, the argmax class (first max wins). */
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
    if (C < 1 || C > 256 || H < 1 || nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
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