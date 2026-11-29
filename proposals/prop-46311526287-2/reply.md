```hypothesis
Family: label-mlp (single hidden-layer ReLU MLP with hidden size tuned on the 20% tuning split).
Why: The linear model (label-linear) cannot capture interactions between the 16 context bytes; a hidden layer enables such interactions. Tuning H ∈ {16,32,64,128} on the held-out tuning split selects the best capacity without overfitting.
Failure signal: If the best H is 0 (linear) or dev accuracy does not exceed 0.3375 (label-linear), the task is essentially linear and this family adds no value.
```

```python
"""label-mlp: single hidden-layer ReLU MLP with hidden size chosen on the tuning split.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Candidate hidden sizes to try on the tuning split
H_CANDIDATES = [16, 32, 64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_inputs(X, types):
    """Return list of encoding matrices E_j (256 x V_j) and concatenated Z (n x sum V_j)."""
    enc = []
    for j, t in enumerate(types):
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

def train_model(Z, y, H, C, rng_seed):
    """Train on Z (n x k), y (n). Return (T, b1, W2, b2) where W2,b2 are None if H=0."""
    n, k = Z.shape
    rng = np.random.default_rng(rng_seed)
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
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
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
    # Build lookup tables T_j (256 x W) where W = H if H>0 else C
    W = H if H else C
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T)  # d x 256 x W
    b1_out = params[1]
    if H:
        W2_out, b2_out = params[2], params[3]
    else:
        W2_out, b2_out = None, None
    return T, b1_out, W2_out, b2_out

def evaluate(Z, y, T, b1, W2, b2, H, C):
    """Return accuracy on (Z, y)."""
    n = Z.shape[0]
    # Forward using the same tables as inference would
    # Z is already one-hot concatenated, but we can compute via T for consistency
    # Actually easier: use the trained params directly.
    # We'll reconstruct the first layer weights from T? Simpler: use the same computation as train.
    # But we have T, b1, W2, b2. We can compute logits for each sample by summing T rows.
    # However, Z is already the concatenated one-hot. We can just do matrix multiply with the first layer weights.
    # But we don't have the first layer weights in original shape; we have T which is E @ W1_part.
    # Since Z = concat(E[x_j]), then Z @ W1 = sum_j T_j[x_j]. So we can compute by looping.
    # For evaluation speed, we can just use the trained params[0] if we kept them. Let's change train_model to return W1 as well.
    # But to keep inference format, we only have T. We'll compute logits by iterating samples (n is small for tune).
    logits = np.zeros((n, C), dtype=np.float32)
    d = T.shape[0]
    for i in range(n):
        acc = b1.copy()
        for j in range(d):
            acc += T[j, Z[i, j]]  # Wait, Z[i] is already concatenated one-hot, not byte indices.
    # This is messy. Let's instead keep the first layer weights (W1) in train_model and use them for evaluation.
    # But the weights file only stores T. For evaluation we can use the same forward as training using W1.
    # We'll modify train_model to return W1 as well (or we can compute logits inside train_model).
    # Simpler: during evaluation, we can use the same forward pass as training using the params list.
    pass

# We'll restructure: train_model returns the params list (W1, b1, W2, b2) and also the encoders.
# Then we can evaluate using the params directly.
# But the final weights file must be in the T format. So we'll convert at the end.

def main():
    global enc  # make enc available for evaluate? Better to pass around.
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Compute encoders on full training data (as label-linear does)
    enc, Z_full = encode_inputs(X, types)
    n_full = Z_full.shape[0]
    tune_size = n_full // 5
    train_size = n_full - tune_size
    Z_train, y_train = Z_full[:train_size], y[:train_size]
    Z_tune, y_tune = Z_full[train_size:], y[train_size:]

    best_H = 0
    best_acc = -1.0
    best_params = None

    for H in H_CANDIDATES:
        # Train on train split
        rng_seed = 1 + H * 1000  # deterministic per H
        # We'll reuse the training loop but need to return params for evaluation
        n, k = Z_train.shape
        rng = np.random.default_rng(rng_seed)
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
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_train[idx], y_train[idx]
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
        # Evaluate on tune split
        W1_tr, b1_tr = params[0], params[1]
        if H:
            W2_tr, b2_tr = params[2], params[3]
            a = Z_tune @ W1_tr + b1_tr
            h = np.maximum(a, 0)
            logits = h @ W2_tr + b2_tr
        else:
            logits = Z_tune @ W1_tr + b1_tr
        pred = logits.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_params = params

    # Retrain on full data with best_H
    n, k = Z_full.shape
    rng = np.random.default_rng(SEED)
    H = best_H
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
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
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

    # Build lookup tables T for inference
    W = H if H else C
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T)  # d x 256 x W
    b1_out = params[1]
    if H:
        W2_out, b2_out = params[2], params[3]
    else:
        W2_out, b2_out = None, None

    # Write weights.bin
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1_out.astype("<f4").tobytes()
    if H:
        out += W2_out.astype("<f4").tobytes()
        out += b2_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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