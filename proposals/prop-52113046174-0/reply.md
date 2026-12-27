```hypothesis
Family: label-fm — a second-order factorization machine over the card's per-byte one-hot columns.
Each column gets a learned linear weight (256 x C) and a learned embedding (256 x C x F); the score uses
the standard FM identity sum_{j<l} <v_j, v_l> = 0.5(||sum_j v_j||^2 - sum_j ||v_j||^2), so training captures
pairwise feature interactions (the main thing GBDT buys on Adult: cap-gain x education, hours x age, ...)
while inference stays a sum of per-column lookup tables. Adult's categorical-heavy structure suits embeddings,
and the emb family already reached 0.8675 with a costlier MLP head; FM should match that. Exported tables make
inference ~1k Ir/item, well under label-gbdt's 7570. F and lr are tuned on the card's tuning split only.
Failure signature: if dev accuracy stays <= ~0.860 across the whole grid, second-order interactions are not
enough here and this family does not beat the GBDT baseline.
```
```python
"""label-fm: second-order factorization machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each column is one-hot over byte values. Score(x) = b_c + sum_j w_j[x_j, c]
    + 0.5 * ( ||sum_j v_j[x_j, c, :]||^2 - sum_j ||v_j[x_j, c, :]||^2 )   (FM pair-interaction identity).
Trained with Adam on softmax cross-entropy. F and lr are picked on the tuning split (last 20% of train.in
in file order), then the model is retrained on all of train. Weights format:
int32 magic 0x464D4C31, d, F, C; float32 LIN[d][256][C]; float32 V[d][256][C*F]; float32 b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x464D4C31
SEED, BATCH = 1, 512
L2W, L2V = 1e-6, 1e-6
GRID_F, GRID_LR = (8, 16, 32), (0.05, 0.15)
TUNE_EPOCHS, TUNE_SAMPLES = 8, 200000
FINAL_SAMPLES, MAX_EPOCHS = 1200000, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class Adam:
    def __init__(self):
        self.t, self.st = 0, {}

    def step(self, params, grads, lr):
        self.t += 1
        bc1 = 1 - 0.9 ** self.t
        bc2 = 1 - 0.999 ** self.t
        for i, (p, g) in enumerate(zip(params, grads)):
            if i not in self.st:
                self.st[i] = [np.zeros_like(p), np.zeros_like(p)]
            m, v = self.st[i]
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= lr * (m / bc1) / (np.sqrt(v / bc2) + 1e-8)


def train_fm(Xi, y, C, F, lr, epochs, seed):
    n, d = Xi.shape
    rng = np.random.default_rng(seed)
    W = [np.zeros((256, C), np.float32) for _ in range(d)]
    V = [rng.normal(0.0, 0.05, (256, C * F)).astype(np.float32) for _ in range(d)]
    b = np.zeros(C, np.float32)
    opt = Adam()
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = Xi[idx], y[idx]
            bs = len(idx)
            Vrow = [V[j][xb[:, j]] for j in range(d)]
            M = np.zeros((bs, C, F), np.float32)
            S = np.zeros((bs, C), np.float32)
            lin = np.zeros((bs, C), np.float32)
            for j in range(d):
                r = Vrow[j].reshape(bs, C, F)
                M += r
                S += (r * r).sum(2)
                lin += W[j][xb[:, j]]
            sc = b + lin + 0.5 * ((M * M).sum(2) - S)
            P = np.exp(sc - sc.max(axis=1, keepdims=True))
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(bs), yy] -= 1.0
            g = (P / bs).astype(np.float32)
            gb = g.sum(0)
            params, grads = [], []
            for j in range(d):
                gw = np.zeros_like(W[j])
                np.add.at(gw, xb[:, j], g)
                params.append(W[j])
                grads.append(gw + L2W * W[j])
            for j in range(d):
                G = (g[:, :, None] * (M - Vrow[j].reshape(bs, C, F))).reshape(bs, C * F)
                gv = np.zeros_like(V[j])
                np.add.at(gv, xb[:, j], G)
                params.append(V[j])
                grads.append(gv + L2V * V[j])
            params.append(b)
            grads.append(gb)
            opt.step(params, grads, lr)
    return W, V, b


def accuracy(Xi, y, W, V, b, C, F):
    n, d = Xi.shape
    correct = 0
    for s in range(0, n, 4096):
        xb = Xi[s:s + 4096]
        bs = len(xb)
        M = np.zeros((bs, C, F), np.float32)
        S = np.zeros((bs, C), np.float32)
        lin = np.zeros((bs, C), np.float32)
        for j in range(d):
            r = V[j][xb[:, j]].reshape(bs, C, F)
            M += r
            S += (r * r).sum(2)
            lin += W[j][xb[:, j]]
        sc = b + lin + 0.5 * ((M * M).sum(2) - S)
        correct += int((sc.argmax(1) == y[s:s + 4096]).sum())
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    Xi = X.astype(np.int64)
    nsub = n - n // 5  # tuning split: last 20% in file order
    Xtr, ytr, Xva, yva = Xi[:nsub], y[:nsub], Xi[nsub:], y[nsub:]
    best, best_cfg = -1.0, None
    for F in GRID_F:
        for lr in GRID_LR:
            tune_epochs = max(1, min(TUNE_EPOCHS, math.ceil(TUNE_SAMPLES / max(nsub, 1))))
            W, V, b = train_fm(Xtr, ytr, C, F, lr, tune_epochs, SEED)
            acc = accuracy(Xva, yva, W, V, b, C, F)
            if acc > best + 1e-12 or (acc == best and best_cfg is not None and (F, lr) < best_cfg):
                best, best_cfg = acc, (F, lr)
    F, lr = best_cfg if best_cfg else (GRID_F[0], GRID_LR[0])
    epochs = min(MAX_EPOCHS, math.ceil(FINAL_SAMPLES / n))
    W, V, b = train_fm(Xi, y, C, F, lr, epochs, SEED)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += np.stack(W).astype("<f4").tobytes()
    out += np.stack(V).astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Score(x)_c = b[c] + sum_j LIN[j][x_j][c]
 *   + 0.5 * ( (sum_f ACCV[c][f])^2 - sum_j sum_f v_j[x_j][c][f]^2 )
 * Output: one byte per input record, the argmax class (first max wins). Format: see train.py. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || F < 1 || F > 4096 || C < 1 || C > 256 ||
        (long)C * F > 65536 ||
        nw != 16 + 4L * ((long)d * 256 * C + (long)d * 256 * C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *LIN = (const float *)(hd + 4);
    const float *V = LIN + (long)d * 256 * C;
    const float *b = V + (long)d * 256 * C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *accv = malloc(sizeof(float) * (long)C * F);
    float *sq = malloc(sizeof(float) * C);
    if (!acc || !accv || !sq) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) { acc[c] = b[c]; sq[c] = 0.0f; }
        for (int j = 0; j < C * F; j++) accv[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *lr_ = LIN + ((long)j * 256 + xi[j]) * C;
            const float *vr = V + ((long)j * 256 + xi[j]) * C * F;
            for (int c = 0; c < C; c++) acc[c] += lr_[c];
            for (int c = 0; c < C; c++) {
                float s2 = 0.0f;
                const float *row = vr + (long)c * F;
                for (int f = 0; f < F; f++) {
                    float v = row[f];
                    accv[c * F + f] += v;
                    s2 += v * v;
                }
                sq[c] += s2;
            }
        }
        unsigned char best = 0;
        float bestsc = -1e30f;
        for (int c = 0; c < C; c++) {
            float m = 0.0f;
            for (int f = 0; f < F; f++) m += accv[c * F + f];
            float sc = acc[c] + 0.5f * (m * m - sq[c]);
            if (c == 0 || sc > bestsc) { bestsc = sc; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```