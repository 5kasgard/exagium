```hypothesis
Family: label-rff — random Fourier Features kernel logistic regression (Rahimi & Recht 2007).
Each byte is encoded like label-linear (ordinal z-scored, categorical one-hot), then mapped through
R random cos features phi = sqrt(2/R) cos(W z + b) with bandwidth gamma, and a linear head is
trained by Adam on [phi, z]. RBF kernels are strong on low-dimensional mixed tabular data like
Adult (kernel methods historically match or beat boosted trees there), and the per-byte table
trick makes inference a sum of table rows: cost ~ d*R adds + R cos + R*C, tunable well below
label-gbdt's 7570 Ir/item. The linear head adds the label-linear signal for free (~+14*C).
Tune (R, gamma) on the last 20% of train.in only, then retrain on all of train.
Failure signature: if tuned dev accuracy stays under 0.8664 even at R=512, the kernel is not
better than boosted trees here and the family should be dropped; if it matches ~0.866 but costs
more than gbdt, the export should shrink R.
```

```python
"""label-rff: random Fourier features kernel logistic regression for label tasks with fixed-size
byte items. python3 -s -P train.py card.json train.in train.key weights.bin (deterministic, seed 1,
single thread). Encoding by the card's per-byte types: ordinal z-scored, categorical one-hot over
training values. Features: phi = sqrt(2/R) cos(Z @ Wp + bp), Wp ~ N(0, gamma^2/k); linear head on Z.
Adam lr 5e-2, L2 1e-4, minibatch 256, epochs min(100, ceil(400000/n)). (R, gamma) chosen on the
tuning split (last 20% of train.in, file order), then retrained on all of train.
Weights: int32 magic 0x31464652, d, R, C; float32 T[d][256][R], bp[R], V[R][C], b2[C],
Tl[d][256][C], bl[C]. Scores: s = b2 + sum_r V[r][c]*sqrt(2/R)*cos(acc_r + bp_r) + lin_c."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-2, 1e-4, 256, 400000, 100
GRID = [(R, g) for R in (128, 256, 512) for g in (0.5, 1.0, 2.0, 4.0)]
MAGIC = 0x31464652  # "RFF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_enc(X, types):
    enc, off = [], 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc.append((((np.arange(256) - mu) / sd)[:, None].astype(np.float32), off))
            off += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append((E, off))
            off += len(vals)
    return enc, off


def featurize(X, enc):
    return np.concatenate([E[X[:, j]] for j, (E, _) in enumerate(enc)], axis=1).astype(np.float32)


def fit(Ztr, ytr, C, R, gamma, seed):
    rng = np.random.default_rng(seed)
    n, k = Ztr.shape
    Wp = (rng.normal(0.0, gamma / math.sqrt(k), (k, R)) ).astype(np.float32)
    bp = rng.uniform(0.0, 2.0 * math.pi, R).astype(np.float32)
    Phi = (np.cos(Ztr @ Wp + bp) * math.sqrt(2.0 / R)).astype(np.float32)
    V = (rng.uniform(-1, 1, (R, C)) * math.sqrt(1.0 / R)).astype(np.float32)
    U = np.zeros((k, C), np.float32)
    b2 = np.zeros(C, np.float32)
    bl = np.zeros(C, np.float32)
    params = [V, b2, U, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            P, zb = Phi[idx], Ztr[idx]
            yy = ytr[idx]
            S = P @ V + b2 + zb @ U + bl
            S = S - S.max(axis=1, keepdims=True)
            Q = np.exp(S); Q /= Q.sum(axis=1, keepdims=True)
            Q[np.arange(len(yy)), yy] -= 1.0
            g = (Q / len(yy)).astype(np.float32)
            grads = [P.T @ g + L2 * V, g.sum(0), zb.T @ g + L2 * U, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return {"Wp": Wp, "bp": bp, "V": V, "U": U, "b2": b2, "bl": bl}


def predict(model, Z):
    Phi = (np.cos(Z @ model["Wp"] + model["bp"]) * math.sqrt(2.0 / PhiR(model))).astype(np.float32)
    return np.argmax(Phi @ model["V"] + model["b2"] + Z @ model["U"] + model["bl"], axis=1)


def PhiR(model):
    return model["Wp"].shape[1]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    enc, k = build_enc(X, card["input"]["types"])
    Z = featurize(X, enc)
    ntr = n - n // 5  # tuning split: last 20% in file order
    best, best_acc, best_R = None, -1.0, 0
    for R, gamma in GRID:
        m = fit(Z[:ntr], y[:ntr], C, R, gamma, SEED)
        acc = float((predict(m, Z[ntr:]) == y[ntr:]).mean())
        if acc > best_acc:  # ties keep the cheaper earlier config (smaller R first)
            best, best_acc, best_R = (R, gamma), acc, R
    R, gamma = best
    model = fit(Z, y, C, R, gamma, SEED)
    Wp, bp, V, U, b2, bl = model["Wp"], model["bp"], model["V"], model["U"], model["b2"], model["bl"]
    T, off = [], 0
    for E, o in enc:
        m = E.shape[1]
        T.append((E @ Wp[off:off + m]).astype(np.float32))
        off += m
    Tl, off = [], 0
    for E, o in enc:
        m = E.shape[1]
        Tl.append((E @ U[off:off + m]).astype(np.float32))
        off += m
    out = struct.pack("<4i", MAGIC, d, R, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += bp.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += np.stack(Tl).astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Scores: acc_r = sum_j T[j][x_j][r]; phi_r = sqrt(2/R)*cosf(acc_r + bp_r);
 * s_c = b2[c] + sum_r V[r*C+c]*phi_r + lin_c, lin_c = bl[c] + sum_j Tl[j][x_j][c].
 * Output: one byte per item, the argmax class (first max wins). Format: see train.py. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d < 1 || R < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * R + R + (long)R * C + C + (long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *bp = T + (long)d * 256 * R;
    const float *V = bp + R;
    const float *b2 = V + (long)R * C;
    const float *Tl = b2 + C;
    const float *bl = Tl + (long)d * 256 * C;
    float scale = sqrtf(2.0f / (float)R);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * R);
    float *phi = malloc(sizeof(float) * R);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int r = 0; r < R; r++) acc[r] = bp[r];
        for (int c = 0; c < C; c++) s[c] = b2[c] + bl[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) acc[r] += t[r];
            const float *tl = Tl + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) s[c] += tl[c];
        }
        for (int r = 0; r < R; r++) phi[r] = scale * cosf(acc[r]);
        for (int r = 0; r < R; r++) {
            float p = phi[r];
            const float *v = V + (long)r * C;
            for (int c = 0; c < C; c++) s[c] += p * v[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```