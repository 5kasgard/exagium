```hypothesis
Family: label-embedding. Each pixel position (0-63) and each possible pixel value (0-16) gets a learned D-dimensional embedding. The 64 embeddings for an image are summed, then a linear layer predicts the digit. This captures non-linear per-pixel effects without the cost of a full MLP. It should beat label-linear (0.9613) on dev because ordinal pixel values have non-monotonic relationships with the class. If dev accuracy ≤ 0.9613, the embedding approach adds no value over linear.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (can be tuned on the tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_DIMS = [8, 16, 32]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_va, y_va, D, C, rng, epochs):
    """Train on (X_tr, y_tr), evaluate on (X_va, y_va). Returns accuracy."""
    n_tr, d = X_tr.shape
    # embeddings: (d, 17, D)
    emb = (rng.normal(0, 0.01, (d, 17, D))).astype(np.float32)
    W = (rng.normal(0, 0.01, (D, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X):
        # X: (n, d) uint8
        n = X.shape[0]
        acc = np.zeros((n, D), np.float32)
        for j in range(d):
            acc += emb[j, X[:, j]]
        scores = acc @ W + b
        return scores

    def loss_grad(scores, y):
        # scores (n, C), y (n,)
        n = scores.shape[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        grad_scores = probs / n
        return grad_scores.astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # forward
            acc = np.zeros((len(yb), D), np.float32)
            for j in range(d):
                acc += emb[j, Xb[:, j]]
            scores = acc @ W + b
            # backward
            g = loss_grad(scores, yb)
            # grads
            gW = acc.T @ g + L2 * W
            gb = g.sum(0)
            # embedding grads: for each position j, accumulate g_emb[j, value] += acc_grad * W^T? Wait.
            # Actually, acc = sum_j emb[j, Xb[:,j]]
            # dL/demb[j, v] = sum_{i: Xb[i,j]=v} (g[i] @ W.T)
            g_acc = g @ W.T  # (batch, D)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = Xb[:, j]
                for v in range(17):
                    mask = (vals == v)
                    if mask.any():
                        g_emb[j, v] = g_acc[mask].sum(0) + L2 * emb[j, v]
            grads = [g_emb, gW, gb]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # evaluate
    scores_va = forward(X_va)
    pred = scores_va.argmax(axis=1)
    acc = (pred == y_va).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_all.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_va = X_all[:split], X_all[split:]
    y_tr, y_va = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))

    best_D = CANDIDATE_DIMS[0]
    best_acc = -1.0
    best_params = None

    for D in CANDIDATE_DIMS:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, D, C, rng, epochs)
        if acc > best_acc:
            best_acc = acc
            best_D = D
            best_params = params

    # retrain on full data with best_D
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # We need a fresh rng for reproducibility? Use same seed but continue? Better to re-seed.
    rng_full = np.random.default_rng(SEED)
    _, final_params = train_eval(X_all, y_all, X_all[:1], y_all[:1], best_D, C, rng_full, epochs_full)
    emb, W, b = final_params

    # Write weights.bin
    # Magic: 0x454D4244 ('DBME' little-endian)
    magic = 0x454D4244
    out = struct.pack("<4i", magic, d, best_D, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embedding inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0-16). Output: one byte class 0-9.
 * Weights format: magic(0x454D4244), d, D, C; embeddings[d][17][D]; W[D][C]; b[C] (all float32 little-endian). */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C != 10 || D <= 0 || D > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 17 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 17 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 17 + xi[j]) * D;
            for (int u = 0; u < D; u++) acc[u] += e[u];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < D; u++) {
            float a = acc[u];
            if (a != 0.0f) {
                const float *w = W + (long)u * C;
                for (int c = 0; c < C; c++) scores[c] += a * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```