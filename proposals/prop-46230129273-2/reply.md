```hypothesis
The label-mlp16 family uses a fixed hidden size of 16, which may be too small for the 16-byte context.  
By tuning the hidden size on the validation split (last 20% of train.in) and selecting from {32, 64, 128}, we can capture more complex n-gram interactions while keeping inference fast (a few thousand multiply-adds per item).  
If the best tuned model does not exceed label-linear's dev accuracy of 0.3375, the hypothesis is false.
```

```python
"""Table family with tuned hidden size for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Searches hidden size on the last 20% of train.in, then trains on all data.
Exports the same format as label-linear/label-mlp16: magic, d, H, C, T[d][256][W], b1[W], (W2[H][C], b2[C] if H>0)."""
import json, math, struct, sys

import numpy as np

# Grid search space
H_CHOICES = [0, 32, 64, 128]
LR_CHOICES = [1e-3, 3e-3]
SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, types, fit_vals=None):
    """Return (Z, encoders) where Z is float32 [n, k] and encoders is list of (type, vals, E)."""
    n, d = X.shape
    enc = []
    for j, t in enumerate(types):
        v = X[:, j]
        if fit_vals is None:
            vals = np.unique(v)
        else:
            vals = fit_vals[j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            enc.append(("ordinal", vals, E))
        else:
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(("categorical", vals, E))
    Z = np.concatenate([E[X[:, j]] for j, (_, _, E) in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc


def train_val_split(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    return X[:-val_size], y[:-val_size], X[-val_size:], y[-val_size:]


def evaluate(Z, y, params, H, C):
    """Return accuracy on given data."""
    W = H if H else C
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
    S = Z @ W1 + b1
    if H:
        H_act = np.maximum(S, 0)
        S = H_act @ W2 + b2
    pred = S.argmax(axis=1)
    return (pred == y).mean()


def fit(X, y, H, LR, rng, epochs, batch, L2):
    """Train on (X,y) and return params list."""
    n, k = X.shape
    C = 65
    W = H if H else C
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = X[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]

    # Split for tuning (last 20% in file order)
    X_tr, y_tr, X_val, y_val = train_val_split(X_all, y_all, 0.2)

    # Fit encoders on training portion
    Z_tr, enc = encode(X_tr, types)
    Z_val, _ = encode(X_val, types, fit_vals=[vals for _, vals, _ in enc])

    best_acc = -1.0
    best_params = None
    best_H = 0
    best_LR = 0

    for H in H_CHOICES:
        for LR in LR_CHOICES:
            rng = np.random.default_rng(SEED)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_tr)))
            params = fit(Z_tr, y_tr, H, LR, rng, epochs, BATCH, L2)
            acc = evaluate(Z_val, y_val, params, H, C)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_H = H
                best_LR = LR

    # Retrain on all data with best config
    Z_all, enc_all = encode(X_all, types)
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_all)))
    final_params = fit(Z_all, y_all, best_H, best_LR, rng, epochs, BATCH, L2)

    # Export weights in the same format as label-linear
    W = best_H if best_H else C
    d = X_all.shape[1]
    # Build T: for each position j, T[j, byte, :] = sum of corresponding columns of W1
    # Since enc_all has one-hot per unique value, we can compute T directly:
    T_list = []
    off = 0
    for _, _, E in enc_all:
        # E is [256, num_unique], W1 slice is [num_unique, W]
        T_list.append((E @ final_params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T_list)  # [d, 256, W]

    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += final_params[1].astype("<f4").tobytes()  # b1
    if best_H:
        out += final_params[2].astype("<f4").tobytes()  # W2
        out += final_params[3].astype("<f4").tobytes()  # b2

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