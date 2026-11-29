```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings). 
Why: Adult has strong pairwise interactions (e.g., education × occupation, marital-status × relationship) that a linear model misses. A rank-4 FM adds only ~140 KB and ~700 FLOPs/item, keeping inference near label-linear speed while capturing 2nd-order effects. 
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```
```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x464D3130, d, k, C; float32 bias[C], w[d][256][C], v[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID_EPOCHS = 15
FINAL_EPOCHS = 80
BATCH = 64
SAMPLES = 600000
LR_GRID = [0.01, 0.03, 0.1]
K_GRID = [2, 4, 8]
L2_GRID = [1e-4, 1e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, w, v, k, C):
    """X: (n, d) uint8. Returns logits (n, C)."""
    n, d = X.shape
    logits = np.broadcast_to(bias, (n, C)).copy()
    # linear term
    for c in range(C):
        for j in range(d):
            logits[:, c] += w[j, X[:, j], c]
    # pairwise interactions
    for c in range(C):
        for i in range(d):
            vi = v[i, X[:, i], c, :]  # (n, k)
            for j in range(i + 1, d):
                vj = v[j, X[:, j], c, :]
                logits[:, c] += np.sum(vi * vj, axis=1)
    return logits


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, epochs, rng):
    n, d = X_tr.shape
    C = 2
    # init
    bias = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, 256, C, k))).astype(np.float32)
    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = 0.0
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            t += 1
            # forward
            logits = fm_forward(Xb, bias, w, v, k, C)
            loss, g_logits = softmax_cross_entropy(logits, yb)
            # gradients
            g_bias = g_logits.sum(axis=0)
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)
            for c in range(C):
                gc = g_logits[:, c]
                # linear grad
                for j in range(d):
                    np.add.at(g_w[j, :, c], Xb[:, j], gc)
                # interaction grad
                for i in range(d):
                    vi = v[i, Xb[:, i], c, :]  # (b, k)
                    for j in range(i + 1, d):
                        vj = v[j, Xb[:, j], c, :]
                        gvi = gc[:, None] * vj
                        gvj = gc[:, None] * vi
                        np.add.at(g_v[i, :, c, :], Xb[:, i], gvi)
                        np.add.at(g_v[j, :, c, :], Xb[:, j], gvj)
            # L2
            g_bias += l2 * bias
            g_w += l2 * w
            g_v += l2 * v
            # Adam update
            def adam_step(param, grad, m, v):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            adam_step(bias, g_bias, m_bias, v_bias)
            adam_step(w, g_w, m_w, v_w)
            adam_step(v, g_v, m_v, v_v)
        # validation
        val_logits = fm_forward(X_val, bias, w, v, k, C)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = (bias.copy(), w.copy(), v.copy())
    return best_params, best_val


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_overall = -1.0
    best_hp = None
    best_params = None

    for k in K_GRID:
        for lr in LR_GRID:
            for l2 in L2_GRID:
                params, val_acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, GRID_EPOCHS, rng)
                if val_acc > best_overall:
                    best_overall = val_acc
                    best_hp = (k, lr, l2)
                    best_params = params

    # final training on all data
    k, lr, l2 = best_hp
    rng_final = np.random.default_rng(SEED)
    final_params, _ = train_fm(X, y, X, y, k, lr, l2, FINAL_EPOCHS, rng_final)
    bias, w, v = final_params

    # write weights.bin
    # magic, d, k, C
    header = struct.pack("<4i", 0x464D3130, d, k, C)
    out = bytearray(header)
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8 per feature). Output: 1 byte class index. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int k = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (C != 2 || d != 14 || k < 1 || k > 8) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16
        + C * sizeof(float)
        + d * 256 * C * sizeof(float)
        + d * 256 * C * k * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *bias = ptr; ptr += C;
    float *w = ptr; ptr += d * 256 * C;
    float *v = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        logits[0] = bias[0]; logits[1] = bias[1];
        // linear
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                logits[c] += w[(j * 256 + xi[j]) * C + c];
            }
        }
        // pairwise
        for (int c = 0; c < C; c++) {
            for (int ii = 0; ii < d; ii++) {
                const float *vi = v + ((ii * 256 + xi[ii]) * C + c) * k;
                for (int jj = ii + 1; jj < d; jj++) {
                    const float *vj = v + ((jj * 256 + xi[jj]) * C + c) * k;
                    float sum = 0.0f;
                    for (int kk = 0; kk < k; kk++) sum += vi[kk] * vj[kk];
                    logits[c] += sum;
                }
            }
        }
        // softmax argmax
        float maxlogit = logits[0] > logits[1] ? logits[0] : logits[1];
        float e0 = expf(logits[0] - maxlogit);
        float e1 = expf(logits[1] - maxlogit);
        float sum = e0 + e1;
        unsigned char best = (e1 / sum > e0 / sum) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```