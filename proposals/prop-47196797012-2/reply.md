```hypothesis
Family: label-fm (factorization machine with per-value embeddings).
Why: Adult income prediction benefits from feature interactions (e.g., education × occupation). A factorization machine models all pairwise interactions via low-rank embeddings (K=4), adding only ~36K parameters over linear baseline. This should boost accuracy over label-linear while keeping inference fast (O(d*K) per item).
Failure: If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item), the model is not worthwhile.
```

```python
import json, math, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
K = 4  # embedding dimension

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    split = int(n * 0.8)
    X_train, X_val = X_bytes[:split], X_bytes[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)

    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    def compute_scores(X_batch):
        batch_size = X_batch.shape[0]
        scores = np.zeros((batch_size, C), np.float32)
        for c in range(C):
            scores[:, c] = bias[c]
        for j in range(d):
            v = X_batch[:, j]
            for c in range(C):
                scores[:, c] += linear[j, v, c]
        sum_emb = np.zeros((batch_size, C, K), np.float32)
        sum_sq_emb = np.zeros((batch_size, C, K), np.float32)
        for j in range(d):
            v = X_batch[:, j]
            for c in range(C):
                e = emb[j, v, c, :]
                sum_emb[:, c, :] += e
                sum_sq_emb[:, c, :] += e * e
        for c in range(C):
            inter = 0.5 * np.sum(sum_emb[:, c, :]**2 - sum_sq_emb[:, c, :], axis=1)
            scores[:, c] += inter
        return scores

    def loss_grad(X_batch, y_batch):
        batch_size = X_batch.shape[0]
        scores = compute_scores(X_batch)
        max_s = np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        grad_scores = probs
        grad_scores[np.arange(batch_size), y_batch] -= 1.0
        grad_scores /= batch_size

        g_bias = np.zeros(C, np.float32)
        g_lin = np.zeros_like(linear)
        g_emb = np.zeros_like(emb)

        sum_emb_batch = np.zeros((batch_size, C, K), np.float32)
        for j in range(d):
            v = X_batch[:, j]
            for c in range(C):
                sum_emb_batch[:, c, :] += emb[j, v, c, :]

        for i in range(batch_size):
            for c in range(C):
                g = grad_scores[i, c]
                g_bias[c] += g
                for j in range(d):
                    v = X_batch[i, j]
                    g_lin[j, v, c] += g
                    g_emb[j, v, c, :] += g * (sum_emb_batch[i, c, :] - emb[j, v, c, :])

        g_bias += L2 * bias
        g_lin += L2 * linear
        g_emb += L2 * emb
        return g_bias, g_lin, g_emb

    best_val_loss = float('inf')
    best_params = None
    best_epoch = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            g_bias, g_lin, g_emb = loss_grad(X_batch, y_batch)
            t += 1
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9**t)
            v_hat = v_bias / (1 - 0.999**t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            m_hat = m_lin / (1 - 0.9**t)
            v_hat = v_lin / (1 - 0.999**t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            m_hat = m_emb / (1 - 0.9**t)
            v_hat = v_emb / (1 - 0.999**t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_scores = compute_scores(X_val)
        val_probs = np.exp(val_scores - np.max(val_scores, axis=1, keepdims=True))
        val_probs /= np.sum(val_probs, axis=1, keepdims=True)
        val_loss = -np.mean(np.log(val_probs[np.arange(len(y_val)), y_val] + 1e-12))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = (bias.copy(), linear.copy(), emb.copy())
            best_epoch = epoch
        elif epoch - best_epoch >= PATIENCE:
            break

    # Retrain on full data for best_epoch+1 epochs
    rng = np.random.default_rng(SEED)
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            g_bias, g_lin, g_emb = loss_grad(X_batch, y_batch)
            t += 1
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9**t)
            v_hat = v_bias / (1 - 0.999**t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            m_hat = m_lin / (1 - 0.9**t)
            v_hat = v_lin / (1 - 0.999**t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            m_hat = m_emb / (1 - 0.9**t)
            v_hat = v_emb / (1 - 0.999**t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 4) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected_floats = C + (long)d * 256 * C + (long)d * 256 * C * K;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {bias[0], bias[1]};
        float sum_emb[2][4] = {{0}};
        float sum_sq_emb[2][4] = {{0}};

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            long base = ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) {
                score[c] += linear[base + c];
                const float *e = emb + (base + c) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_emb[c][kk] += val;
                    sum_sq_emb[c][kk] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                inter += sum_emb[c][kk] * sum_emb[c][kk] - sum_sq_emb[c][kk];
            }
            score[c] += 0.5f * inter;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```