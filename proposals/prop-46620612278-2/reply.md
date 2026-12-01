```hypothesis
Family: label-factorized (factorized linear model with per-position embeddings).
Reason: The linear model uses 4096 one-hot features (16×256). Factorizing the weight matrix into per-position embeddings (256×E) and a shared output matrix (E×65) drastically reduces parameters (from ~266k to ~133k for E=32) while capturing character similarities. This acts as strong regularization on the small dataset (24k examples) and should improve accuracy over label-linear (0.3375). Inference cost is O(16·E + E·65), still very fast.
Failure: If validation accuracy on the tuning split does not exceed 0.3375, or if inference instructions per item exceed label-linear by more than 2×.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
EMBED_DIMS = [16, 32, 64]   # tuning grid
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
GRID_EPOCHS = 10
FINAL_EPOCHS = 25
MAGIC = 0x46414354  # "FACT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_loop(X, y, d, C, E, rng, epochs, lr, l2, batch, m_emb, v_emb, m_V, v_V, t_start):
    n = X.shape[0]
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(E, C)).astype(np.float32)
    m_emb[:] = 0; v_emb[:] = 0
    m_V[:] = 0; v_V[:] = 0
    t = t_start
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            emb_sum = np.zeros((B, E), dtype=np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j], :]

            logits = emb_sum @ V
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            grad_V = emb_sum.T @ probs
            d_emb_sum = probs @ V.T
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], d_emb_sum)

            grad_V += l2 * V
            grad_emb += l2 * emb

            t += 1
            m_V *= 0.9; m_V += 0.1 * grad_V
            v_V *= 0.999; v_V += 0.001 * grad_V * grad_V
            m_hat_V = m_V / (1 - 0.9 ** t)
            v_hat_V = v_V / (1 - 0.999 ** t)
            V -= lr * m_hat_V / (np.sqrt(v_hat_V) + 1e-8)

            m_emb *= 0.9; m_emb += 0.1 * grad_emb
            v_emb *= 0.999; v_emb += 0.001 * grad_emb * grad_emb
            m_hat_emb = m_emb / (1 - 0.9 ** t)
            v_hat_emb = v_emb / (1 - 0.999 ** t)
            emb -= lr * m_hat_emb / (np.sqrt(v_hat_emb) + 1e-8)
    return emb, V, t

def evaluate(X, y, d, C, E, emb, V):
    emb_sum = np.zeros((X.shape[0], E), dtype=np.float32)
    for j in range(d):
        emb_sum += emb[j, X[:, j], :]
    logits = emb_sum @ V
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]   # 16
    C = card["classes"]          # 65

    n = X.shape[0]
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_E = EMBED_DIMS[0]
    best_acc = -1.0
    best_emb = None
    best_V = None

    # Buffers for Adam state (reused)
    m_emb = np.zeros((d, 256, max(EMBED_DIMS)), dtype=np.float32)
    v_emb = np.zeros_like(m_emb)
    m_V = np.zeros((max(EMBED_DIMS), C), dtype=np.float32)
    v_V = np.zeros_like(m_V)

    for E in EMBED_DIMS:
        # Slice buffers to current E
        m_emb_E = m_emb[:, :, :E]
        v_emb_E = v_emb[:, :, :E]
        m_V_E = m_V[:E, :]
        v_V_E = v_V[:E, :]

        emb, V, _ = train_loop(train_X, train_y, d, C, E, rng, GRID_EPOCHS, LR, L2, BATCH,
                               m_emb_E, v_emb_E, m_V_E, v_V_E, 0)
        acc = evaluate(val_X, val_y, d, C, E, emb, V)
        if acc > best_acc:
            best_acc = acc
            best_E = E
            best_emb = emb.copy()
            best_V = V.copy()

    # Retrain on all data with best_E
    rng = np.random.default_rng(SEED)
    m_emb_full = np.zeros((d, 256, best_E), dtype=np.float32)
    v_emb_full = np.zeros_like(m_emb_full)
    m_V_full = np.zeros((best_E, C), dtype=np.float32)
    v_V_full = np.zeros_like(m_V_full)

    emb_final, V_final, _ = train_loop(X, y, d, C, best_E, rng, FINAL_EPOCHS, LR, L2, BATCH,
                                       m_emb_full, v_emb_full, m_V_full, v_V_full, 0)

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, d, best_E, C)
    out += emb_final.astype("<f4").tobytes()
    out += V_final.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x46414354) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * E + (long)E * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *V = emb + (long)d * 256 * E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int e = 0; e < E; e++) acc[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) acc[e] += eptr[e];
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int e = 0; e < E; e++) sum += acc[e] * V[(long)e * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```