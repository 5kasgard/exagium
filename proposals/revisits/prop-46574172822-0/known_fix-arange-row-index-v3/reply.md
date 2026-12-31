```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise feature interactions (e.g., education × occupation, marital-status × relationship). A low-rank FM captures these with O(d·k) parameters and O(d·k) inference, cheaper than MLP/GBDT. We treat all 14 bytes as categorical (256 values each) and learn a bias, per-value linear weights, and per-value k-dimensional embeddings. Hyperparameters (k, lr, L2) are chosen on the last 20% of train.in (file order). If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear, the model does not improve.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in in file order)
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.003, 0.001]
L2_CHOICES = [1e-4, 1e-5]
EPOCHS = 50
BATCH = 64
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


def fm_forward(X, bias, linear, emb, k):
    """X: (n, d) uint8. Returns scores (n,)."""
    n, d = X.shape
    # linear part
    lin = bias + np.sum(linear[np.arange(d), X.T], axis=0)  # (n,)
    # interaction part via FM trick: 0.5 * ( (sum_v)^2 - sum(v^2) )
    # emb shape (d, 256, k) -> gather to (n, d, k)
    gathered = emb[np.arange(d), X.T]  # (d, n, k) -> transpose to (n, d, k)
    gathered = gathered.transpose(1, 0, 2)
    sum_emb = gathered.sum(axis=1)          # (n, k)
    sum_sq = (sum_emb ** 2).sum(axis=1)     # (n,)
    sq_sum = (gathered ** 2).sum(axis=(1, 2))  # (n,)
    inter = 0.5 * (sum_sq - sq_sum)
    return lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, d, k, lr, l2, epochs, batch, rng):
    n = X_tr.shape[0]
    # init
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    m_b, v_b = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bsz = len(yb)

            # forward
            gathered = emb[np.arange(d), xb.T].transpose(1, 0, 2)  # (bsz, d, k)
            sum_emb = gathered.sum(axis=1)                         # (bsz, k)
            sum_sq = (sum_emb ** 2).sum(axis=1)                    # (bsz,)
            sq_sum = (gathered ** 2).sum(axis=(1, 2))              # (bsz,)
            inter = 0.5 * (sum_sq - sq_sum)
            lin = bias + np.sum(linear[np.arange(d), xb.T], axis=0)
            scores = lin + inter
            probs = sigmoid(scores)
            grad_scores = (probs - yb).astype(np.float32)          # (bsz,)

            # gradients
            g_bias = grad_scores.mean()
            # linear gradient: for each feature j, value v, sum grad_scores[i] where xb[i,j]==v
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad_scores)
            g_lin /= bsz
            g_lin += 2 * l2 * linear

            # embedding gradient
            g_emb = np.zeros_like(emb)
            # d(inter)/d_emb_j = grad_scores * (sum_emb - emb_j)
            for j in range(d):
                vals = xb[:, j]
                diff = (sum_emb - gathered[:, j, :]) * grad_scores[:, None]  # (bsz, k)
                np.add.at(g_emb[j], vals, diff)
            g_emb /= bsz
            g_emb += 2 * l2 * emb

            # Adam updates
            t += 1
            # bias
            m_b = beta1 * m_b + (1 - beta1) * g_bias
            v_b = beta2 * v_b + (1 - beta2) * g_bias * g_bias
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_lin_hat / (np.sqrt(v_lin_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            emb -= lr * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

    # validation accuracy
    val_scores = fm_forward(X_val, bias, linear, emb, k)
    val_preds = (val_scores > 0).astype(np.int64)
    val_acc = (val_preds == y_val).mean()
    return val_acc, (bias, linear, emb)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2

    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_weights = None
    best_cfg = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # each config gets deterministic init/shuffle
                cfg_rng = np.random.default_rng(SEED)
                acc, weights = train_fm(X_tr, y_tr, X_val, y_val, d, k, lr, l2, EPOCHS, BATCH, cfg_rng)
                if acc > best_acc:
                    best_acc = acc
                    best_weights = weights
                    best_cfg = (k, lr, l2)

    # retrain on full data with best config
    k, lr, l2 = best_cfg
    full_rng = np.random.default_rng(SEED)
    _, (bias, linear, emb) = train_fm(X, y, X_val, y_val, d, k, lr, l2, EPOCHS, BATCH, full_rng)

    # pack weights: magic, d, k, C, bias, linear[d*256], emb[d*256*k]
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([bias], dtype="<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 32 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *linear = p; p += (long)d * 256;
    const float *emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = (float *)malloc(sizeof(float) * k);
    float *emb_j = (float *)malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = bias;
        for (int u = 0; u < k; u++) sum_emb[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            score += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) sum_emb[u] += e[u];
        }

        float sum_sq = 0.0f, sq_sum = 0.0f;
        for (int u = 0; u < k; u++) sum_sq += sum_emb[u] * sum_emb[u];
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) sq_sum += e[u] * e[u];
        }
        score += 0.5f * (sum_sq - sq_sum);

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```