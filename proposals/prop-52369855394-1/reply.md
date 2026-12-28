```hypothesis
Family: label-distill — ensemble-of-MLPs teacher distilled into a tiny one-hidden-layer table student.
Teachers: 3 independent two-hidden-layer ReLU nets (48→24) trained with different seeds on one-hot labels; their averaged softmax at temperature 2 is a smoother, lower-variance target than any single net, so a 16-unit student should reach ensemble-like accuracy. Inference is one table accumulation over 64 bytes plus a 16×10 layer (~6-7k instructions/item), cheaper than label-gbdt (41.7k) and label-mlp2l (35k). Optdigits is small (2867 items) and low-dimensional, so numpy training of 3 teachers + 1 student fits easily in the 20-min budget; everything is seeded, so reproduce gives byte-identical weights. Failure mode: if distillation targets don't help, the student should land near label-mlp16 (0.977) at best; if dev accuracy is below 0.975 or cost exceeds mlp16's, the family does not work here.
```

```python
"""Distilled-ensemble family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: fixed seeds, single thread)
Three two-hidden-layer ReLU teachers (48, 24 units, seeds 1..3) are trained with Adam on one-hot labels;
their averaged softmax at temperature 2.0, mixed with the true label, distills into a 16-unit one-hidden-layer
student (Adam, same schedule). Weights (MAGIC 0x444C5331): int32 magic, d, H, C; float32 T[d][256][H] with the
first layer folded per byte value, then float32 b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x444C5331
N_TEACHERS, T_HIDDEN = 3, (48, 24)
HIDDEN, TEMP, ALPHA = 16, 2.0, 0.5
SEED, LR, L2, BATCH, SAMPLES = 1, 3e-3, 1e-4, 64
T_EPOCHS, S_EPOCHS, MAX_EPOCHS = 150, 200, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def adam_train(Z, Tg, hidden, seed, epochs):
    """Full-batch-per-minibatch Adam on soft cross-entropy targets Tg (n x C)."""
    n, k = Z.shape
    rng = np.random.default_rng(seed)
    sizes = [k] + list(hidden)
    L = len(sizes) - 1
    params = []
    for i in range(L):
        params.append((rng.uniform(-1, 1, (sizes[i], sizes[i + 1])) * math.sqrt(6.0 / sizes[i])).astype(np.float32))
        params.append(np.zeros(sizes[i + 1], np.float32))
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, tg = Z[idx], Tg[idx]
            acts, pres = [z], []
            for i in range(L):
                a = acts[-1] @ params[2 * i] + params[2 * i + 1]
                pres.append(a)
                acts.append(np.maximum(a, 0.0) if i < L - 1 else a)
            S = acts[-1] - acts[-1].max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            g = ((P - tg) / len(idx)).astype(np.float32)
            grads = [None] * len(params)
            for i in range(L - 1, -1, -1):
                grads[2 * i] = acts[i].T @ g + L2 * params[2 * i]
                grads[2 * i + 1] = g.sum(0)
                if i > 0:
                    g = (g @ params[2 * i].T) * (pres[i - 1] > 0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def logits(params, Z):
    L = len(params) // 2
    a = Z
    for i in range(L):
        a = a @ params[2 * i] + params[2 * i + 1]
        if i < L - 1:
            a = np.maximum(a, 0.0)
    return a


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    # ordinal z-score encoding by the card's per-byte types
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

    onehot = np.zeros((n, C), np.float32)
    onehot[np.arange(n), y] = 1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # teachers: hard-label training, then temperature-averaged soft probabilities
    soft = np.zeros((n, C), np.float64)
    for k in range(N_TEACHERS):
        params = adam_train(Z, onehot, T_HIDDEN, SEED + k, min(T_EPOCHS, epochs))
        L = logits(params, Z).astype(np.float64) / TEMP
        L -= L.max(axis=1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(axis=1, keepdims=True)
        soft += P / N_TEACHERS
    targets = (ALPHA * soft + (1.0 - ALPHA) * onehot).astype(np.float32)

    # student: single hidden layer distilled from the ensemble
    sparams = adam_train(Z, targets, (HIDDEN,), SEED + N_TEACHERS, min(S_EPOCHS, epochs))
    W1, b1, W2, b2 = sparams

    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = (struct.pack("<4i", MAGIC, d, HIDDEN, C)
           + np.stack(T).astype("<f4").tobytes()
           + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Distilled-ensemble student (one ReLU layer, table-encoded first layer): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format (see train.py): int32 magic 0x444C5331, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x444C5331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 1 || H < 1 || C < 1 || C > 256 ||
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