```hypothesis
Family: label-emb (embedding + linear). Learned per-feature embeddings (dim E=4) for all 14 byte columns capture category similarities better than one-hot linear, while keeping inference fast (56-d dense dot product). Trained with Adam on full data after tuning E and LR on the last 20% of train.in. Failure if dev accuracy ≤ 0.8524 (label-linear) or CPU cost ≥ 719 Ir/item.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (tuned on the last 20% of train.in)
SEED = 1
LR_GRID = [1e-3, 3e-3]
E_GRID = [4, 8]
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


def train_eval(X_tr, y_tr, X_val, y_val, E, lr, seed):
    rng = np.random.default_rng(seed)
    n_tr, d = X_tr.shape
    C = 2
    # embeddings: (d * 256, E)
    emb = (rng.normal(0, 0.01, (d * 256, E))).astype(np.float32)
    W = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return (probs / len(y)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # flat indices for embedding lookup
            flat_idx = xb.astype(np.int32) + np.arange(d, dtype=np.int32) * 256
            emb_batch = emb[flat_idx.reshape(-1)].reshape(-1, d * E)
            logits = emb_batch @ W + b
            g = softmax_grad(logits, yb)
            # gradients
            gW = emb_batch.T @ g + L2 * W
            gb = g.sum(axis=0)
            g_emb_flat = (g @ W.T).reshape(-1, E)
            # scatter-add into emb gradient
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, flat_idx.reshape(-1), g_emb_flat)
            g_emb += L2 * emb
            grads = [g_emb, gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # validation accuracy
    flat_idx_val = X_val.astype(np.int32) + np.arange(d, dtype=np.int32) * 256
    emb_val = emb[flat_idx_val.reshape(-1)].reshape(-1, d * E)
    logits_val = emb_val @ W + b
    preds = logits_val.argmax(axis=1)
    acc = (preds == y_val).mean()
    return acc, (emb, W, b)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    n_tr = int(0.8 * n)  # last 20% for tuning
    X_train, y_train = X[:n_tr], y[:n_tr]
    X_tune, y_tune = X[n_tr:], y[n_tr:]

    best_acc, best_cfg, best_params = -1, None, None
    for E in E_GRID:
        for lr in LR_GRID:
            acc, params = train_eval(X_train, y_train, X_tune, y_tune, E, lr, SEED)
            if acc > best_acc:
                best_acc, best_cfg, best_params = acc, (E, lr), params
    E, lr = best_cfg
    # retrain on full data
    _, final_params = train_eval(X, y, X[:1], y[:1], E, lr, SEED)  # dummy val
    emb, W, b = final_params

    MAGIC = 0x454D4244  # "EMBD"
    out = struct.pack("<4i", MAGIC, d, E, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C != 2 || d != 14 || E < 1 || E > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long emb_sz = (long)d * 256 * E;
    long W_sz = (long)d * E * C;
    long b_sz = C;
    long expected = 16 + 4L * (emb_sz + W_sz + b_sz);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + emb_sz;
    const float *b = W + W_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d * E; j++) acc[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int k = 0; k < E; k++) acc[j * E + k] = e[k];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d * E; j++) {
            float a = acc[j];
            if (a != 0.0f) {
                for (int c = 0; c < C; c++) scores[c] += a * W[(long)j * C + c];
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```