```hypothesis
Family: label-emb (embedding + linear). Treats each of the 14 byte features as categorical, learns a dense embedding (size 8) per feature value, then a linear classifier on concatenated embeddings. Captures non-linear ordinal effects and reduces variance vs. one-hot linear. Should beat label-linear (0.8524) with similar or lower cost (no hidden layer, just one matmul). Failure if dev accuracy ≤ 0.8524 or Ir/item > 2000.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori; could be tuned on the 20% tuning split)
E = 8                # embedding size per feature
SEED = 1
LR_GRID = [0.03, 0.01, 0.003]
L2_GRID = [1e-4, 1e-5]
TUNE_EPOCHS = 5
FINAL_EPOCHS = 20
BATCH = 256

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning (file order)
    split = int(0.8 * n)
    idx_train = np.arange(split)
    idx_tune = np.arange(split, n)

    rng = np.random.default_rng(SEED)

    def init_params():
        # embeddings: (d, 256, E)
        emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
        # linear: (d*E, C)
        W = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, C))).astype(np.float32)
        b = np.zeros(C, np.float32)
        return emb, W, b

    def forward(emb, W, b, Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # gather embeddings -> (batch, d, E)
        emb_batch = emb[np.arange(d), Xb.T].transpose(1, 0, 2)  # (batch, d, E)
        flat = emb_batch.reshape(batch, d * E)                 # (batch, d*E)
        scores = flat @ W + b                                  # (batch, C)
        return scores, flat, emb_batch

    def loss_grad(scores, yb):
        # scores: (batch, C), yb: (batch,)
        batch = scores.shape[0]
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        return probs / batch  # dL/dscores

    def train_loop(emb, W, b, X_tr, y_tr, epochs, lr, l2):
        # Adam state
        m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
        m_W, v_W = np.zeros_like(W), np.zeros_like(W)
        m_b, v_b = np.zeros_like(b), np.zeros_like(b)
        t = 0
        n_tr = X_tr.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                Xb, yb = X_tr[idx], y_tr[idx]
                scores, flat, emb_batch = forward(emb, W, b, Xb)
                g_scores = loss_grad(scores, yb)  # (batch, C)
                # grad W, b
                g_W = flat.T @ g_scores + l2 * W   # (d*E, C)
                g_b = g_scores.sum(axis=0)         # (C,)
                # grad embeddings
                g_flat = g_scores @ W.T            # (batch, d*E)
                g_emb_batch = g_flat.reshape(Xb.shape[0], d, E)  # (batch, d, E)
                g_emb = np.zeros_like(emb)
                np.add.at(g_emb, (np.arange(d), Xb.T), g_emb_batch.transpose(1, 0, 2))
                g_emb += l2 * emb
                # Adam updates
                t += 1
                for param, grad, m, v in [(emb, g_emb, m_emb, v_emb),
                                          (W, g_W, m_W, v_W),
                                          (b, g_b, m_b, v_b)]:
                    m *= 0.9; m += 0.1 * grad
                    v *= 0.999; v += 0.001 * grad * grad
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return emb, W, b

    def evaluate(emb, W, b, X_ev, y_ev):
        scores, _, _ = forward(emb, W, b, X_ev)
        pred = scores.argmax(axis=1)
        return (pred == y_ev).mean()

    # Grid search on tuning split
    best_acc = -1.0
    best_cfg = None
    best_params = None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            emb, W, b = init_params()
            emb, W, b = train_loop(emb, W, b, X[idx_train], y[idx_train], TUNE_EPOCHS, lr, l2)
            acc = evaluate(emb, W, b, X[idx_tune], y[idx_tune])
            if acc > best_acc:
                best_acc = acc
                best_cfg = (lr, l2)
                best_params = (emb.copy(), W.copy(), b.copy())

    # Retrain on all data with best config
    lr, l2 = best_cfg
    emb, W, b = init_params()
    emb, W, b = train_loop(emb, W, b, X, y, FINAL_EPOCHS, lr, l2)

    # Save weights: magic, d, E, C; then embeddings (d*256*E), W (d*E*C), b (C)
    magic = 0x454D424C  # "L B M E" little-endian
    header = struct.pack("<4i", magic, d, E, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb: embedding + linear classifier for tabular byte features.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || E < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)d * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, sizeof(float) * (size_t)d * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int k = 0; k < E; k++) acc[j * E + k] += e[k];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int k = 0; k < d * E; k++) {
            float ak = acc[k];
            if (ak != 0.0f) {
                const float *w = W + (long)k * C;
                for (int c = 0; c < C; c++) scores[c] += ak * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```