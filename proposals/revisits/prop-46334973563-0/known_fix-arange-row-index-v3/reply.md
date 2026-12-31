```hypothesis
Family: label-fm (factorization machine with per-field embeddings). 
Adult's 14 mixed ordinal/categorical features benefit from pairwise interactions captured by low-rank embeddings, 
often surpassing linear models on tabular data. If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-mlp16, 
the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
EPOCHS_FULL = 20
LR = 0.01
L2 = 1e-4
K_CANDIDATES = [8, 16]  # embedding sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, W_lin, V, d, k):
    """X: (n, d) uint8. Returns logits (n,)"""
    n = X.shape[0]
    lin = w0 + np.sum(W_lin[np.arange(d), X.T], axis=0)  # (n,)
    # Efficient interaction: 0.5 * ( (sum V)^2 - sum V^2 )
    S = np.zeros((n, k), dtype=np.float32)
    S_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        Vj = V[j, X[:, j]]  # (n, k)
        S += Vj
        S_sq += Vj * Vj
    inter = 0.5 * np.sum(S * S - S_sq, axis=1)
    return lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, d, k, epochs, lr, l2, seed):
    """Returns (w0, W_lin, V) and validation accuracy."""
    rng = np.random.default_rng(seed)
    n_tr = X_tr.shape[0]
    # init
    w0 = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # forward
            lin = w0 + np.sum(W_lin[np.arange(d), Xb.T], axis=0)
            S = np.zeros((len(idx), k), dtype=np.float32)
            S_sq = np.zeros((len(idx), k), dtype=np.float32)
            for j in range(d):
                Vj = V[j, Xb[:, j]]
                S += Vj
                S_sq += Vj * Vj
            inter = 0.5 * np.sum(S * S - S_sq, axis=1)
            logits = lin + inter
            # loss gradient: dL/dlogit = sigmoid(logit) - y
            sig = 1.0 / (1.0 + np.exp(-logits))
            dlogit = (sig - yb).astype(np.float32)  # (batch,)
            # gradients
            gw0 = np.sum(dlogit) + l2 * w0
            gW = np.zeros_like(W_lin)
            gV = np.zeros_like(V)
            for j in range(d):
                vals = Xb[:, j]
                # linear gradient
                np.add.at(gW[j], vals, dlogit)
                gW[j] += l2 * W_lin[j]
                # embedding gradient: dlogit_i * (S_i - V_{j, vals_i})
                for u in range(k):
                    np.add.at(gV[j, :, u], vals, dlogit * (S[:, u] - V[j, vals, u]))
                gV[j] += l2 * V[j]
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            W_lin -= lr * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
    # validation accuracy
    logits_val = fm_forward(X_val, w0, W_lin, V, d, k)
    pred_val = (logits_val > 0).astype(np.int64)
    acc = np.mean(pred_val == y_val)
    return w0, W_lin, V, acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # hyperparameter search on tuning split
    best_k = K_CANDIDATES[0]
    best_acc = -1.0
    for k in K_CANDIDATES:
        _, _, _, acc = train_fm(X_tr, y_tr, X_val, y_val, d, k, epochs=10, lr=LR, l2=L2, seed=SEED)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # retrain on full data
    w0, W_lin, V, _ = train_fm(X, y, X_val, y_val, d, best_k, epochs=EPOCHS_FULL, lr=LR, l2=L2, seed=SEED)

    # write weights.bin
    # magic "FML1" = 0x464D4C31
    out = struct.pack("<4i", 0x464D4C31, d, best_k, C)
    out += struct.pack("<f", w0)
    out += W_lin.astype("<f4").tobytes()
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
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W_lin = p + 1;
    const float *V = W_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = w0;
        for (int j = 0; j < d; j++) {
            logit += W_lin[j * 256 + xi[j]];
            const float *Vj = V + (long)j * 256 * k + (long)xi[j] * k;
            for (int u = 0; u < k; u++) S[u] = Vj[u];
            // We'll accumulate S and S_sq in the loop below, but need to do it after collecting all Vj.
        }
        // Efficient interaction: 0.5 * ( (sum V)^2 - sum V^2 )
        float inter = 0.0f;
        float sum_sq = 0.0f;
        // First compute S = sum V_j
        memset(S, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *Vj = V + (long)j * 256 * k + (long)xi[j] * k;
            for (int u = 0; u < k; u++) S[u] += Vj[u];
        }
        // Compute sum S^2 and sum V_j^2
        for (int u = 0; u < k; u++) inter += S[u] * S[u];
        for (int j = 0; j < d; j++) {
            const float *Vj = V + (long)j * 256 * k + (long)xi[j] * k;
            for (int u = 0; u < k; u++) sum_sq += Vj[u] * Vj[u];
        }
        inter = 0.5f * (inter - sum_sq);
        logit += inter;

        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(S);
    return 0;
}
```