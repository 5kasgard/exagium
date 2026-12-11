```hypothesis
Factorization Machine (FM) with per-field embeddings captures pairwise feature interactions efficiently. 
Adult has mixed ordinal/categorical features; FMs excel on such tabular data and often beat linear models. 
With embedding size k=8, inference is O(d*k) ≈ 112 ops/item, far cheaper than GBDT/MLP. 
If dev accuracy ≤ label-linear (0.8524) or Ir/item > 2000, the model does not meet its goal.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning on last 20% of train.in
GRID = {
    'k': [4, 8, 16],
    'lr': [0.03, 0.1, 0.3],
    'l2': [1e-4, 1e-3, 1e-2],
    'epochs': [20, 50, 100],
    'batch': [64, 256],
}
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, w0, wb, V, k):
    """X: (n, d) uint8, wb: (d, 256), V: (d, 256, k) -> logits (n,)"""
    n, d = X.shape
    # linear part
    lin = w0 + np.sum(wb[np.arange(d), X], axis=1)
    # interaction part: 0.5 * ( (sum v)^2 - sum(v^2) )
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v2 = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        v = V[j, X[:, j]]  # (n, k)
        sum_v += v
        sum_v2 += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    return lin + inter

def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, epochs, batch, rng):
    n, d = X_tr.shape
    # initialize
    w0 = np.float32(0.0)
    wb = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_wb, v_wb = np.zeros_like(wb), np.zeros_like(wb)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X_tr[idx]
            yb = y_tr[idx]
            t += 1
            # forward
            lin = w0 + np.sum(wb[np.arange(d), xb], axis=1)
            sum_v = np.zeros((len(idx), k), dtype=np.float32)
            sum_v2 = np.zeros((len(idx), k), dtype=np.float32)
            for j in range(d):
                v = V[j, xb[:, j]]
                sum_v += v
                sum_v2 += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits = lin + inter
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            g = (p - yb).astype(np.float32)  # (batch,)
            # gradients
            gw0 = g.mean()
            gwb = np.zeros_like(wb)
            gV = np.zeros_like(V)
            for j in range(d):
                # linear bias gradient
                np.add.at(gwb[j], xb[:, j], g)
                gwb[j] /= len(idx)
                # embedding gradient
                v = V[j, xb[:, j]]  # (batch, k)
                sum_v_j = sum_v - v  # sum over other fields
                # d inter / d v = sum_v_j
                grad_v = g[:, None] * sum_v_j  # (batch, k)
                np.add.at(gV[j], xb[:, j], grad_v)
                gV[j] /= len(idx)
            # L2 regularization
            gwb += l2 * wb
            gV += l2 * V
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)

            m_wb = beta1 * m_wb + (1 - beta1) * gwb
            v_wb = beta2 * v_wb + (1 - beta2) * gwb * gwb
            m_hat = m_wb / (1 - beta1 ** t)
            v_hat = v_wb / (1 - beta2 ** t)
            wb -= lr * m_hat / (np.sqrt(v_hat) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits = fm_forward(X_val, w0, wb, V, k)
        val_pred = (val_logits > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = (w0.copy(), wb.copy(), V.copy())
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_overall = -1.0
    best_hp = None
    best_model = None

    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for epochs in GRID['epochs']:
                    for batch in GRID['batch']:
                        val_acc, params = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, epochs, batch, rng)
                        if val_acc > best_overall:
                            best_overall = val_acc
                            best_hp = (k, lr, l2, epochs, batch)
                            best_model = params
    print(f"Best hyperparams: k={best_hp[0]}, lr={best_hp[1]}, l2={best_hp[2]}, epochs={best_hp[3]}, batch={best_hp[4]}, val_acc={best_overall:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparams
    k, lr, l2, epochs, batch = best_hp
    _, final_params = train_fm(X, y, X_val[:1], y_val[:1], k, lr, l2, epochs, batch, rng)  # dummy val
    w0, wb, V = final_params

    # write weights.bin
    # magic 0x464D4C31, d, k, C, then float32: w0, wb[d*256], V[d*256*k]
    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += wb.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *wb = p + 1;
    const float *V = wb + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(k * sizeof(float));
    float *sum_v2 = (float *)malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        memset(sum_v, 0, k * sizeof(float));
        memset(sum_v2, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            score += wb[(long)j * 256 + v];
            const float *emb = V + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float ev = emb[f];
                sum_v[f] += ev;
                sum_v2[f] += ev * ev;
            }
        }
        for (int f = 0; f < k; f++) score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v); free(sum_v2);
    return 0;
}
```