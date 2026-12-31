```hypothesis
Family: label-fm (factorization machine).  The Adult task has 14 mixed ordinal/categorical fields where pairwise interactions (e.g., education × occupation) are known to be predictive.  A factorization machine learns a weight per field-value and a low-rank embedding per field-value, capturing all pairwise interactions in O(d·k) time (d=14, k=8).  This should exceed label-linear accuracy (0.852) while staying far cheaper than label-gbdt (785 ns/item).  Failure: dev accuracy ≤ 0.852 or inference cost > 200 ns/item.
```

```python
"""label-fm: Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Trains on last 20% tuning split to pick embedding dim k ∈ {4,8,16}, then retrains on all data.
Weights format: magic 0x464D3130, int32 d, k, C; float32 bias, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, w, v):
    """X: (B, d) uint8. Returns scores (B,)"""
    B, d = X.shape
    k = v.shape[2]
    # linear part
    lin = bias + np.sum(w[np.arange(d), X.T], axis=0)  # (B,)
    # interaction part: 0.5 * ( (sum_v)^2 - sum_v_sq )
    sum_v = np.zeros((B, k), dtype=np.float32)
    sum_v_sq = np.zeros((B, k), dtype=np.float32)
    for j in range(d):
        v_j = v[j, X[:, j], :]          # (B, k)
        sum_v += v_j
        sum_v_sq += v_j * v_j
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    return lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, k, rng):
    n, d = X_tr.shape
    C = 2
    # init
    bias = np.float32(0.0)
    w = (rng.uniform(-0.01, 0.01, (d, 256))).astype(np.float32)
    v = (rng.uniform(-0.01, 0.01, (d, 256, k))).astype(np.float32)
    params = [bias, w, v]
    # Adam state
    m_bias = np.float32(0.0); v_bias = np.float32(0.0)
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    t = 0
    best_val_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X_tr[idx]
            yb = y_tr[idx].astype(np.float32)
            B = len(yb)
            # forward
            score = fm_forward(Xb, bias, w, v)
            p = 1.0 / (1.0 + np.exp(-score))
            # gradient of loss w.r.t score
            grad_score = (p - yb).astype(np.float32)  # (B,)
            # bias grad
            g_bias = np.mean(grad_score)
            # w grad
            g_w = np.zeros_like(w)
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(g_w[j], vals, grad_score)
            g_w /= B
            g_w += L2 * w
            # v grad
            g_v = np.zeros_like(v)
            # compute sum_v and sum_v_sq for this batch
            sum_v = np.zeros((B, k), dtype=np.float32)
            sum_v_sq = np.zeros((B, k), dtype=np.float32)
            for j in range(d):
                v_j = v[j, Xb[:, j], :]
                sum_v += v_j
                sum_v_sq += v_j * v_j
            # interaction gradient: for each feature j, each example i, each factor f:
            # d inter / d v_{j, x_{ij}, f} = (sum_v_{i,f} - v_{j, x_{ij}, f})
            for j in range(d):
                v_j = v[j, Xb[:, j], :]          # (B, k)
                factor = (sum_v - v_j) * grad_score[:, None]  # (B, k)
                np.add.at(g_v[j], Xb[:, j], factor)
            g_v /= B
            g_v += L2 * v
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # w
            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # v
            m_v = 0.9 * m_v + 0.1 * g_v
            v_v = 0.999 * v_v + 0.001 * g_v * g_v
            v -= LR * (m_v / (1 - 0.9 ** t)) / (np.sqrt(v_v / (1 - 0.999 ** t)) + 1e-8)
        # validation accuracy
        val_score = fm_forward(X_val, bias, w, v)
        val_pred = (val_score > 0).astype(np.int64)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (bias.copy(), w.copy(), v.copy())
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # split: last 20% for tuning (by file order)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_k = 8
    best_acc = -1.0
    best_all = None
    for k in K_CHOICES:
        params, acc = train_fm(X_tr, y_tr, X_val, y_val, k, rng)
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_all = params
    # retrain on full data with best_k
    print(f"chosen k={best_k} val_acc={best_acc:.4f}", file=sys.stderr)
    bias, w, v = best_all
    # continue training on full data for a few more epochs (optional)
    # We'll just use the best_params from validation (already trained on 80%).
    # To be safe, we can do one more pass on full data with small LR.
    # But the contract says "train on all of train" after choosing settings.
    # So we do a short full-data fine-tuning.
    n_full = X.shape[0]
    epochs_full = min(5, math.ceil(SAMPLES / n_full))
    for _ in range(epochs_full):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx].astype(np.float32)
            B = len(yb)
            score = fm_forward(Xb, bias, w, v)
            p = 1.0 / (1.0 + np.exp(-score))
            grad_score = (p - yb).astype(np.float32)
            g_bias = np.mean(grad_score)
            g_w = np.zeros_like(w)
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(g_w[j], vals, grad_score)
            g_w /= B
            g_w += L2 * w
            g_v = np.zeros_like(v)
            sum_v = np.zeros((B, v.shape[2]), dtype=np.float32)
            for j in range(d):
                v_j = v[j, Xb[:, j], :]
                sum_v += v_j
            for j in range(d):
                v_j = v[j, Xb[:, j], :]
                factor = (sum_v - v_j) * grad_score[:, None]
                np.add.at(g_v[j], Xb[:, j], factor)
            g_v /= B
            g_v += L2 * v
            # Adam update (reuse state? simpler: just SGD with LR)
            bias -= LR * g_bias
            w -= LR * g_w
            v -= LR * g_v
    # write weights
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0/1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *bias = (const float *)(wb + 16);
    const float *w = bias + 1;
    const float *v = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = bias[0];
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_v_sq, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            score += w[(long)j * 256 + val];
            const float *vj = v + ((long)j * 256 + val) * k;
            for (int f = 0; f < k; f++) {
                float vv = vj[f];
                sum_v[f] += vv;
                sum_v_sq[f] += vv * vv;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_v[f] * sum_v[f] - sum_v_sq[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```