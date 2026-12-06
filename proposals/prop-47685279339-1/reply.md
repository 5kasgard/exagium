```hypothesis
Family: label-embmlp — positional byte embeddings + one ReLU hidden layer.
Why: The 16-byte context is a fixed window; n-grams (label-kn) capture local statistics but cannot learn distributed similarities between bytes or positions. Learned embeddings per position share statistical strength across the 256 byte values, and a hidden layer models non-linear interactions. This should exceed the 0.5157 of label-kn on this small dataset.
Failure: If dev accuracy ≤ 0.5157, the added capacity does not help or overfits.
```

```python
"""label-embmlp: positional embeddings + one ReLU layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys
import numpy as np

# hyperparameter grid (tuned on the 20% hold-out)
GRID = {
    'E': [32, 64],
    'H': [128, 256],
    'LR': [1e-3, 3e-3],
    'L2': [1e-4, 1e-3],
}
SEED = 1
BATCH = 128
MAX_EPOCHS = 20
SAMPLES_PER_EPOCH = 600000  # same as label-linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_eval(X_tr, y_tr, X_va, y_va, E, H, LR, L2, rng):
    d = X_tr.shape[1]
    C = 65
    # embeddings: (d, 256, E)
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    # hidden weights: (d, E, H)
    W1 = (rng.uniform(-1, 1, (d, E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # output weights: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    best_acc, best_params = -1.0, None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            bs = len(yb)

            # forward
            # embeddings: (bs, d, E)
            e = emb[xb]  # advanced indexing
            # hidden pre-act: sum over positions of e @ W1[pos] + b1
            h_pre = np.einsum('bde,deh->bh', e, W1) + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # gradients
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T * (h_pre > 0)
            gW1 = np.einsum('bde,bh->deh', e, gh) + L2 * W1
            gb1 = gh.sum(0)
            # embedding gradients: for each position, scatter-add
            # gh shape (bs, H), W1 shape (d, E, H) -> gemb shape (d, 256, E)
            gemb = np.zeros_like(emb)
            for pos in range(d):
                # xb[:,pos] gives byte indices for this position
                # we need to accumulate gh @ W1[pos].T for each example
                # gemb[pos, xb[:,pos], :] += gh @ W1[pos].T
                # vectorized via np.add.at
                grad_emb_pos = gh @ W1[pos].T  # (bs, E)
                np.add.at(gemb[pos], xb[:, pos], grad_emb_pos)
            gemb += L2 * emb

            grads = [gemb, gW1, gb1, gW2, gb2]
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        e_va = emb[X_va]
        h_va = np.maximum(np.einsum('bde,deh->bh', e_va, W1) + b1, 0)
        logits_va = h_va @ W2 + b2
        pred = logits_va.argmax(1)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    return best_acc, best_params

def final_train(X, y, E, H, LR, L2, init_params, rng):
    d = X.shape[1]
    C = 65
    emb, W1, b1, W2, b2 = init_params
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)
            e = emb[xb]
            h_pre = np.einsum('bde,deh->bh', e, W1) + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T * (h_pre > 0)
            gW1 = np.einsum('bde,bh->deh', e, gh) + L2 * W1
            gb1 = gh.sum(0)
            gemb = np.zeros_like(emb)
            for pos in range(d):
                grad_emb_pos = gh @ W1[pos].T
                np.add.at(gemb[pos], xb[:, pos], grad_emb_pos)
            gemb += L2 * emb
            grads = [gemb, gW1, gb1, gW2, gb2]
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 16 and C == 65

    # split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_score = -1.0
    best_cfg = None
    best_init = None

    # grid search
    for E in GRID['E']:
        for H in GRID['H']:
            for LR in GRID['LR']:
                for L2 in GRID['L2']:
                    rng_trial = np.random.default_rng(SEED + hash((E, H, LR, L2)) % 2**32)
                    acc, init_params = train_eval(X_tr, y_tr, X_va, y_va, E, H, LR, L2, rng_trial)
                    if acc > best_score:
                        best_score = acc
                        best_cfg = (E, H, LR, L2)
                        best_init = init_params

    # final training on all data
    E, H, LR, L2 = best_cfg
    rng_final = np.random.default_rng(SEED + 12345)
    final_params = final_train(X, y, E, H, LR, L2, best_init, rng_final)
    emb, W1, b1, W2, b2 = final_params

    # write weights: magic, d, E, H, C, then embeddings, W1, b1, W2, b2 (all float32 little-endian)
    magic = 0x454D424D  # 'EMBM'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: positional embeddings + one ReLU layer.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    expected *= 4; // float32 bytes
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden layer: sum over positions of emb[pos, byte] @ W1[pos] + b1
        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int pos_i = 0; pos_i < d; pos_i++) {
            uint8_t byte = xi[pos_i];
            const float *e = emb + ((long)pos_i * 256 + byte) * E;
            const float *w = W1 + ((long)pos_i * E * H);
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * w[(long)v * H + u];
                h[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;

        // output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) logits[c] += hu * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```