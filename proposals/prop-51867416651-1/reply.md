```hypothesis
Family: label-bagmlp — a bagged ensemble of E=8 small single-hidden-layer ReLU MLPs (H=32 each), each trained on a bootstrap resample of the z-scored pixels with its own seed, logits averaged. Because summing softmax logits over members is linear in the hidden layer, the whole ensemble exports as ONE table in the exact label-linear/label-mlp16 format: concatenated hidden pre-activations (Htot=256) with W2 rows scaled by 1/E, so inference is a single pass over 64 byte-lookup tables plus 256 ReLUs — no per-member loops. Bootstrap averaging cuts the variance that costs single small MLPs accuracy on optdigits (mlp16: 0.977), and single-hidden ReLU nets are near the top single-model accuracy here (mlp2l 0.9864), so I expect ~0.983–0.988, beating label-gbdt at comparable or lower cost (~25k Ir/item vs 41k). Falsification: if dev accuracy of the merged ensemble does not exceed 0.979 (gbdt), or sits at/below single-MLP accuracy, bagging adds nothing here and the family fails.
```
```python
"""label-bagmlp: bagged ensemble of single-hidden-layer ReLU MLPs for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed seeds, single thread)
Each of E members trains (Adam, lr 3e-3, L2 1e-4, minibatch 64) on a bootstrap resample; logits are averaged.
Averaging is linear in the hidden layer, so the ensemble exports as ONE table (MAGIC 0x54424C31):
int32 d, Htot=E*H, C; float32 T[d][256][Htot], b1[Htot], W2[Htot][C] (rows scaled 1/E), b2[C]."""
import json, math, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np

E, H = 8, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_member(Z, y, idx, C, k, rng):
    n = len(idx)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = idx[rng.permutation(n)]
        for s in range(0, n, BATCH):
            sel = order[s:s + BATCH]
            z, yy = Z[sel], y[sel]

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
    return W1, b1, W2, b2


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C, n = X.shape[1], card["classes"], len(y)
    rng = np.random.default_rng(SEED)
    # shared encoding: ordinal z-score per byte over the full training set
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E_0[X[:, j]] for j, E_0 in enumerate(enc)], axis=1).astype(np.float32)
    k = Z.shape[1]
    Htot = E * H
    T = np.zeros((d, 256, Htot), np.float32)
    b1t = np.zeros(Htot, np.float32)
    W2t = np.zeros((Htot, C), np.float32)
    b2t = np.zeros(C, np.float32)
    for e in range(E):
        idx = rng.integers(0, n, size=n)  # bootstrap resample
        W1, b1, W2, b2 = train_member(Z, y, idx.astype(np.int64), C, k, rng)
        off = 0
        for j, E_0 in enumerate(enc):
            T[j, :, e * H:(e + 1) * H] = E_0.astype(np.float32) @ W1[off:off + 64 * 1] if False else (E_0 @ W1[off:off + E_0.shape[1]])
            off += E_0.shape[1]
        b1t[e * H:(e + 1) * H] = b1
        W2t[e * H:(e + 1) * H] = W2 / float(E)  # logit averaging folded into W2
        b2t += b2 / float(E)
    out = struct.pack("<4i", 0x54424C31, d, Htot, C)
    out += T.astype("<f4").tobytes() + b1t.astype("<f4").tobytes()
    out += W2t.astype("<f4").tobytes() + b2t.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-bagmlp inference: merged bagged-MLP table, same format as label-mlp16.
 * ./infer weights.bin in.rec N — output per item: one byte, argmax class (first max wins). */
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
    if (d < 1 || H < 1 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H; u++) acc[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) acc[u] += t[u];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```