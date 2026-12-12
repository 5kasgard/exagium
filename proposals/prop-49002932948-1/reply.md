```hypothesis
Family: label-embed-mlp. Per-position byte embeddings (dim E) fed into a 1- or 2-layer MLP (hidden size H, ReLU). Embeddings capture byte similarities and positional context; MLP models interactions. Precomputes first-layer weights into lookup tables for fast inference (same format as label-linear). Tuned on last 20% of train.in (E in {16,32,64}, H in {64,128,256}). Expected to beat Kneser-Ney (0.5157) by learning distributed representations; if dev accuracy ≤0.51, embeddings insufficient for this data size.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
CONFIGS = [
    {"E": 16, "H": 64, "LR": 3e-3, "L2": 1e-4, "EPOCHS": 50, "BATCH": 64},
    {"E": 32, "H": 128, "LR": 3e-3, "L2": 1e-4, "EPOCHS": 50, "BATCH": 64},
    {"E": 64, "H": 256, "LR": 1e-3, "L2": 1e-4, "EPOCHS": 50, "BATCH": 64},
    {"E": 32, "H": 0, "LR": 3e-3, "L2": 1e-4, "EPOCHS": 50, "BATCH": 64},  # linear
]

SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, config, rng):
    n, d = X.shape
    C = 65
    E = config["E"]
    H = config["H"]
    LR = config["LR"]
    L2 = config["L2"]
    BATCH = config["BATCH"]
    EPOCHS = config["EPOCHS"]
    W = H if H > 0 else C

    # embeddings: (d, 256, E)
    embed = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
    # first layer weights: (d*E, W)
    W1 = (rng.uniform(-1, 1, (d * E, W)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H > 0:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [embed, W1, b1, W2, b2]
    else:
        params = [embed, W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            # embedding lookup
            emb = np.empty((B, d, E), np.float32)
            for j in range(d):
                emb[:, j] = embed[j, xb[:, j]]
            flat = emb.reshape(B, d * E)

            # forward
            if H > 0:
                h = flat @ W1 + b1
                h_relu = np.maximum(h, 0)
                logits = h_relu @ W2 + b2
            else:
                logits = flat @ W1 + b1

            # loss gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            # backward
            if H > 0:
                grad_W2 = h_relu.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(0)
                grad_h_relu = grad_logits @ W2.T
                grad_h = grad_h_relu * (h > 0)
                grad_W1 = flat.T @ grad_h + L2 * W1
                grad_b1 = grad_h.sum(0)
                grad_flat = grad_h @ W1.T
                grad_emb = grad_flat.reshape(B, d, E)
                grad_embed = np.zeros_like(embed)
                for j in range(d):
                    np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j])
                grad_embed += L2 * embed
                grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = flat.T @ grad_logits + L2 * W1
                grad_b1 = grad_logits.sum(0)
                grad_flat = grad_logits @ W1.T
                grad_emb = grad_flat.reshape(B, d, E)
                grad_embed = np.zeros_like(embed)
                for j in range(d):
                    np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j])
                grad_embed += L2 * embed
                grads = [grad_embed, grad_W1, grad_b1]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def evaluate(params, X, y):
    n, d = X.shape
    embed, W1, b1 = params[0], params[1], params[2]
    if len(params) > 3:
        W2, b2 = params[3], params[4]
        H = W2.shape[0]
    else:
        H = 0
    E = embed.shape[2]
    W = H if H > 0 else 65

    emb = np.empty((n, d, E), np.float32)
    for j in range(d):
        emb[:, j] = embed[j, X[:, j]]
    flat = emb.reshape(n, d * E)
    if H > 0:
        h = flat @ W1 + b1
        h_relu = np.maximum(h, 0)
        logits = h_relu @ W2 + b2
    else:
        logits = flat @ W1 + b1
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_valid, y_valid = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_config = None

    for config in CONFIGS:
        config_rng = np.random.default_rng(SEED + hash(str(config)) % 2**32)
        params = train_model(X_train, y_train, config, config_rng)
        acc = evaluate(params, X_valid, y_valid)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_config = config

    # Retrain on full data
    full_rng = np.random.default_rng(SEED + 12345)
    final_params = train_model(X, y, best_config, full_rng)

    embed, W1, b1 = final_params[0], final_params[1], final_params[2]
    d, _, E = embed.shape
    H = best_config["H"]
    C = 65
    W = H if H > 0 else C

    # Precompute T = embed @ W1 for each position and byte
    T = np.empty((d, 256, W), np.float32)
    for j in range(d):
        T[j] = embed[j] @ W1

    # Write weights.bin in TBL1 format (magic 0x54424C31)
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H > 0:
        W2, b2 = final_params[3], final_params[4]
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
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