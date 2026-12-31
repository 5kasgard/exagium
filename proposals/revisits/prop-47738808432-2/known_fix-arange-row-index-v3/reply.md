```hypothesis
Family: label-fm (Factorization Machine for tabular byte features). It models pairwise feature interactions via low-rank embeddings, capturing non-linearities that linear models miss. The Adult dataset has known interactions (e.g., education × occupation). FM adds only O(d * 256 * k) parameters (k=4) and inference cost ~14*k FLOPs, so it should beat label-linear (0.8524) while staying fast. If dev accuracy ≤ 0.8524 or instructions/item > 2000, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning on last 20% of train.in
GRID = {
    'k': [2, 4, 8],
    'lr': [0.01, 0.03],
    'l2': [1e-4, 1e-3],
    'epochs': [15],
    'batch': [256],
}
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, L, E, k):
    """X: (n, d) uint8 indices. Returns scores (n,)"""
    n, d = X.shape
    lin = w0 + np.sum(L[np.arange(d), X.T], axis=0)
    emb = E[np.arange(d), X.T].transpose(1, 0, 2)
    sum_emb = np.sum(emb, axis=1)
    sum_sq_emb = np.sum(emb * emb, axis=1)
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq_emb, axis=1)
    return lin + inter

def train_fm(X_train, y_train, X_val, y_val, d, k, lr, l2, epochs, batch, rng):
    w0 = 0.0
    L = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    E = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_L, v_L = np.zeros_like(L), np.zeros_like(L)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1
    best_weights = None
    n = X_train.shape[0]
    for epoch in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = perm[s:s+batch]
            Xb = X_train[idx]
            yb = y_train[idx]
            bs = Xb.shape[0]
            lin = w0 + np.sum(L[np.arange(d), Xb.T], axis=0)
            emb = E[np.arange(d), Xb.T].transpose(1, 0, 2)
            sum_emb = np.sum(emb, axis=1)
            sum_sq_emb = np.sum(emb * emb, axis=1)
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq_emb, axis=1)
            scores = lin + inter
            p = sigmoid(scores)
            g = (p - yb).astype(np.float32)
            grad_w0 = np.mean(g)
            grad_L = np.zeros_like(L)
            for j in range(d):
                np.add.at(grad_L[j], Xb[:, j], g)
            grad_L /= bs
            grad_L += l2 * L
            grad_E = np.zeros_like(E)
            for j in range(d):
                v_j = E[j, Xb[:, j]]
                g_exp = g[:, np.newaxis]
                grad_v_j = g_exp * (sum_emb - v_j)
                np.add.at(grad_E[j], Xb[:, j], grad_v_j)
            grad_E /= bs
            grad_E += l2 * E
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (grad_w0 * grad_w0)
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            m_L = beta1 * m_L + (1 - beta1) * grad_L
            v_L = beta2 * v_L + (1 - beta2) * (grad_L * grad_L)
            m_L_hat = m_L / (1 - beta1 ** t)
            v_L_hat = v_L / (1 - beta2 ** t)
            L -= lr * m_L_hat / (np.sqrt(v_L_hat) + eps)
            m_E = beta1 * m_E + (1 - beta1) * grad_E
            v_E = beta2 * v_E + (1 - beta2) * (grad_E * grad_E)
            m_E_hat = m_E / (1 - beta1 ** t)
            v_E_hat = v_E / (1 - beta2 ** t)
            E -= lr * m_E_hat / (np.sqrt(v_E_hat) + eps)
        val_scores = fm_forward(X_val, w0, L, E, k)
        val_pred = (sigmoid(val_scores) > 0.5).astype(np.int64)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = (w0.copy(), L.copy(), E.copy())
    return best_weights, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_train = int(0.8 * n)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]
    rng = np.random.default_rng(SEED)
    best_overall_acc = -1
    best_hparams = None
    best_weights = None
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for epochs in GRID['epochs']:
                    for batch in GRID['batch']:
                        weights, val_acc = train_fm(X_train, y_train, X_val, y_val, d, k, lr, l2, epochs, batch, rng)
                        if val_acc > best_overall_acc:
                            best_overall_acc = val_acc
                            best_hparams = (k, lr, l2, epochs, batch)
                            best_weights = weights
    print(f"Best hparams: k={best_hparams[0]}, lr={best_hparams[1]}, l2={best_hparams[2]}, epochs={best_hparams[3]}, batch={best_hparams[4]}, val_acc={best_overall_acc:.4f}", file=sys.stderr)
    k, lr, l2, epochs, batch = best_hparams
    rng_full = np.random.default_rng(SEED)
    final_weights, _ = train_fm(X, y, X, y, d, k, lr, l2, epochs, batch, rng_full)
    w0, L, E = final_weights
    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular byte features.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || d != 14) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *ptr = (const float *)(hd + 4);
    float w0 = *ptr++;
    const float *L = ptr; ptr += d * 256;
    const float *E = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_sq_emb = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        for (int j = 0; j < d; j++) {
            score += L[j * 256 + xi[j]];
        }
        memset(sum_emb, 0, sizeof(float) * k);
        memset(sum_sq_emb, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            const float *ej = E + (j * 256 + xi[j]) * k;
            for (int u = 0; u < k; u++) {
                float v = ej[u];
                sum_emb[u] += v;
                sum_sq_emb[u] += v * v;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            inter += sum_emb[u] * sum_emb[u] - sum_sq_emb[u];
        }
        score += 0.5f * inter;
        float p = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(sum_emb);
    free(sum_sq_emb);
    return 0;
}
```