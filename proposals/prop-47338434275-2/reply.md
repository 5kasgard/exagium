```hypothesis
Factorization Machine (FM) with low-rank embeddings (k=4) adds pairwise feature interactions to a linear model.
The Adult dataset has known interactions (e.g., education × occupation) that a linear model misses.
Inference cost is O(d·k) = 14·4 = 56 multiply-adds per item, far below label-mlp16.
If dev accuracy does not exceed label-linear (0.8524), interactions are not learnable with this rank or data.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
GRID_K = [2, 4, 8]
GRID_LR = [0.01, 0.03, 0.1]
L2 = 1e-4
EPOCHS_TUNE = 5
EPOCHS_FULL = 10
BATCH = 64
SAMPLES_CAP = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def forward(X, bias, LW, Emb, k):
    n, d = X.shape
    logit = np.full(n, bias, dtype=np.float32)
    for j in range(d):
        logit += LW[j, X[:, j]]
    sum_vec = np.zeros((n, k), dtype=np.float32)
    sum_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        e = Emb[j, X[:, j]]
        sum_vec += e
        sum_sq += e * e
    inter = 0.5 * np.sum(sum_vec * sum_vec - sum_sq, axis=1)
    logit += inter
    return 1.0 / (1.0 + np.exp(-logit))


def accuracy(X, y, bias, LW, Emb, k):
    p = forward(X, bias, LW, Emb, k)
    pred = (p > 0.5).astype(np.int64)
    return np.mean(pred == y)


def train_model(X, y, k, lr, epochs, rng):
    n, d = X.shape
    bias = 0.0
    LW = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    Emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    m_b, v_b = 0.0, 0.0
    m_LW, v_LW = np.zeros_like(LW), np.zeros_like(LW)
    m_Emb, v_Emb = np.zeros_like(Emb), np.zeros_like(Emb)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(idx)
            # forward
            logit = bias
            for j in range(d):
                logit += LW[j, xb[:, j]]
            sum_vec = np.zeros((B, k), np.float32)
            sum_sq = np.zeros((B, k), np.float32)
            for j in range(d):
                e = Emb[j, xb[:, j]]
                sum_vec += e
                sum_sq += e * e
            inter = 0.5 * np.sum(sum_vec * sum_vec - sum_sq, axis=1)
            logit += inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = p - yb  # (B,)
            # gradients
            g_bias = grad.mean()
            g_LW = np.zeros_like(LW)
            for j in range(d):
                np.add.at(g_LW[j], xb[:, j], grad)
            g_LW /= B
            g_Emb = np.zeros_like(Emb)
            # vectorized embedding gradient
            feat_idx = np.repeat(np.arange(d), B)
            ex_idx = np.tile(np.arange(B), d)
            vals = xb.T.flatten()
            grad_rep = np.repeat(grad, d)
            sum_vec_rep = np.repeat(sum_vec, d, axis=0)
            emb_batch = Emb[feat_idx, vals]
            for j in range(d):
                mask = (feat_idx == j)
                if np.any(mask):
                    v = vals[mask]
                    g = grad_rep[mask][:, None]
                    sv = sum_vec_rep[mask]
                    eb = emb_batch[mask]
                    np.add.at(g_Emb[j], v, g * (sv - eb))
            g_Emb /= B
            # L2
            g_bias += L2 * bias
            g_LW += L2 * LW
            g_Emb += L2 * Emb
            # Adam
            t += 1
            m_b = 0.9 * m_b + 0.1 * g_bias
            v_b = 0.999 * v_b + 0.001 * g_bias * g_bias
            bias -= lr * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)
            m_LW = 0.9 * m_LW + 0.1 * g_LW
            v_LW = 0.999 * v_LW + 0.001 * g_LW * g_LW
            LW -= lr * (m_LW / (1 - 0.9 ** t)) / (np.sqrt(v_LW / (1 - 0.999 ** t)) + 1e-8)
            m_Emb = 0.9 * m_Emb + 0.1 * g_Emb
            v_Emb = 0.999 * v_Emb + 0.001 * g_Emb * g_Emb
            Emb -= lr * (m_Emb / (1 - 0.9 ** t)) / (np.sqrt(v_Emb / (1 - 0.999 ** t)) + 1e-8)
    return bias, LW, Emb


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    n_tune = n // 5
    train_X, train_y = X[:n - n_tune], y[:n - n_tune]
    tune_X, tune_y = X[n - n_tune:], y[n - n_tune:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_model = None
    for k in GRID_K:
        for lr in GRID_LR:
            model = train_model(train_X, train_y, k, lr, EPOCHS_TUNE, rng)
            acc = accuracy(tune_X, tune_y, *model, k)
            if acc > best_acc:
                best_acc, best_cfg, best_model = acc, (k, lr), model
    k, lr = best_cfg
    final_model = train_model(X, y, k, lr, EPOCHS_FULL, rng)
    bias, LW, Emb = final_model
    magic = 0x464D31  # 'FM1'
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += LW.astype("<f4").tobytes()
    out += Emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 8) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + d * 256 + d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *LW = p + 1;
    const float *Emb = p + 1 + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = calloc(k, sizeof(float));
    float *sum_sq = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        memset(sum_vec, 0, k * sizeof(float));
        memset(sum_sq, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += LW[j * 256 + v];
            const float *e = Emb + (j * 256 + v) * k;
            for (int dim = 0; dim < k; dim++) {
                float ev = e[dim];
                sum_vec[dim] += ev;
                sum_sq[dim] += ev * ev;
            }
        }
        float inter = 0.0f;
        for (int dim = 0; dim < k; dim++) {
            inter += 0.5f * (sum_vec[dim] * sum_vec[dim] - sum_sq[dim]);
        }
        logit += inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```