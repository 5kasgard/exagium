```hypothesis
Family: label-smallmlp (small MLP with one hidden layer, table-based inference).
Why: Optdigits is a small tabular dataset where a tiny MLP (8-16 hidden units) typically outperforms linear models. Table-based inference keeps CPU cost low (similar to label-linear but with a small ReLU layer). Grid search on the tuning split selects the best size/regularization.
Failure: If dev accuracy <= label-linear (0.9613) or CPU cost exceeds label-mlp16 (8685 Ir/item).
```

```python
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json, math, struct, sys
import numpy as np

# Grid search space
H_CHOICES = [8, 12, 16]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-3]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n = X_all.shape[0]
    split = int(0.8 * n)
    idx_train = np.arange(split)
    idx_val = np.arange(split, n)
    X_train, y_train = X_all[idx_train], y_all[idx_train]
    X_val, y_val = X_all[idx_val], y_all[idx_val]

    best_acc = -1.0
    best_config = None
    best_enc = None

    for H in H_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # Compute encoding on training split
                enc = []
                for j, t in enumerate(card["input"]["types"]):
                    v = X_train[:, j].astype(np.float64)
                    if t == "ordinal":
                        mu, sd = v.mean(), v.std() or 1.0
                        enc.append(((np.arange(256) - mu) / sd)[:, None])
                    else:
                        vals = np.unique(X_train[:, j])
                        E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
                        enc.append(E)
                Z_train = np.concatenate([E[X_train[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
                Z_val = np.concatenate([E[X_val[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
                k = Z_train.shape[1]

                rng = np.random.default_rng(SEED)
                W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
                b1 = np.zeros(H, np.float32)
                W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
                b2 = np.zeros(C, np.float32)
                params = [W1, b1, W2, b2]
                state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
                t = 0
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
                for _ in range(epochs):
                    order = rng.permutation(len(X_train))
                    for s in range(0, len(X_train), BATCH):
                        idx = order[s:s+BATCH]
                        z, yy = Z_train[idx], y_train[idx]
                        a = z @ W1 + b1
                        h = np.maximum(a, 0)
                        logits = h @ W2 + b2
                        logits = logits - logits.max(axis=1, keepdims=True)
                        P = np.exp(logits)
                        P /= P.sum(axis=1, keepdims=True)
                        P[np.arange(len(yy)), yy] -= 1.0
                        g = (P / len(yy)).astype(np.float32)
                        gh = (g @ W2.T) * (a > 0)
                        grads = [
                            z.T @ gh + l2 * W1,
                            gh.sum(0),
                            h.T @ g + l2 * W2,
                            g.sum(0)
                        ]
                        t += 1
                        for i, (p, gr) in enumerate(zip(params, grads)):
                            m, v = state[i]
                            m *= 0.9; m += 0.1 * gr
                            v *= 0.999; v += 0.001 * gr * gr
                            p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

                # Validation accuracy
                a_val = Z_val @ W1 + b1
                h_val = np.maximum(a_val, 0)
                logits_val = h_val @ W2 + b2
                preds = logits_val.argmax(axis=1)
                acc = (preds == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_config = (H, lr, l2)
                    best_enc = enc

    print(f"Best config: H={best_config[0]}, lr={best_config[1]}, l2={best_config[2]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    H, lr, l2 = best_config
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X_all[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X_all[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z_all = np.concatenate([E[X_all[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    k = Z_all.shape[1]

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_all[idx], y_all[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + l2 * W1,
                gh.sum(0),
                h.T @ g + l2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables T
    off = 0
    T = []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    W = H
    out = struct.pack("<4i", 0x54424C31, d, H, C) + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```