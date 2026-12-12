```hypothesis
Family: label-mlp1h – a one-hidden-layer MLP with ReLU whose hidden size (0,4,8,16,32) is chosen on the last 20% of train.in (validation split) then retrained on all train data.
Why: optdigits has nonlinear pixel interactions; a small MLP captures this while tuning prevents overfitting and keeps inference cost low. Beating label-linear (0.9613) shows nonlinearity helps; matching it at lower cost would mean a smaller hidden size suffices.
Failure signal: if no hidden size yields validation accuracy >0.9613, the task is essentially linear and this family adds unnecessary complexity.
```

```python
"""label-mlp1h: one-hidden-layer MLP with tuned hidden size.
train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

CANDIDATE_H = [0, 4, 8, 16, 32]
SEED = 12345
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_encoding(X_tr, types):
    """Fit per-byte encoding on training split X_tr (n x d). Returns list of (256, W_j) float32 tables."""
    enc = []
    for j, t in enumerate(types):
        v = X_tr[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
        else:
            vals = np.unique(X_tr[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def apply_encoding(X, enc):
    """X: (n, d) uint8 -> Z: (n, K) float32 concatenated encoded features."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_model(Z, y, H, C, rng):
    """Train on Z (n, K), return params [W1, b1, (W2, b2)] and final epoch count."""
    n, K = Z.shape
    W = H if H else C
    if H:
        W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((K, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            if H:
                a = z @ params[0] + params[1]
                h = np.maximum(a, 0)
                logits = h @ params[2] + params[3]
            else:
                logits = z @ params[0] + params[1]
            # softmax cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_out = (probs / len(yy)).astype(np.float32)
            # backward
            if H:
                gW2 = h.T @ grad_out + L2 * params[2]
                gb2 = grad_out.sum(0)
                gh = grad_out @ params[2].T
                gh *= (a > 0)
                gW1 = z.T @ gh + L2 * params[0]
                gb1 = gh.sum(0)
                grads = [gW1, gb1, gW2, gb2]
            else:
                gW1 = z.T @ grad_out + L2 * params[0]
                gb1 = grad_out.sum(0)
                grads = [gW1, gb1]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_model(Z, y, params, H):
    if H:
        a = Z @ params[0] + params[1]
        h = np.maximum(a, 0)
        logits = h @ params[2] + params[3]
    else:
        logits = Z @ params[0] + params[1]
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def pack_weights(card, enc, params, H):
    d = card["input"]["bytes"]
    C = card["classes"]
    W = H if H else C
    # T: list of (256, W) for each input byte
    T = []
    off = 0
    for E in enc:
        w = E.shape[1]
        T.append((E @ params[0][off:off + w]).astype(np.float32))
        off += w
    T = np.stack(T)  # (d, 256, W)
    b1 = params[1].astype(np.float32)
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]

    n = X.shape[0]
    val_size = n // 5  # last 20%
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_H = 0
    best_acc = -1.0
    best_params = None
    best_enc = None

    for H in CANDIDATE_H:
        rng = np.random.default_rng(SEED + H)
        enc = make_encoding(X_tr, types)
        Z_tr = apply_encoding(X_tr, enc)
        Z_val = apply_encoding(X_val, enc)
        params = train_model(Z_tr, y_tr, H, C, rng)
        acc = eval_model(Z_val, y_val, params, H)
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_params = params
            best_enc = enc

    # Retrain on full data with best_H
    rng = np.random.default_rng(SEED + best_H + 1000)
    enc_full = make_encoding(X, types)
    Z_full = apply_encoding(X, enc_full)
    params_full = train_model(Z_full, y, best_H, C, rng)

    weights = pack_weights(card, enc_full, params_full, best_H)
    open(sys.argv[4], "wb").write(weights)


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