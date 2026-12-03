```hypothesis
Family: label-fm (Factorization Machine with per-feature embeddings).
Why: Adult has 14 mixed-type features; a degree-2 FM captures pairwise interactions via low-rank embeddings (O(d*k) inference), which should beat linear models on accuracy while staying far faster than GBDT/MLP. The model is deterministic, tiny (<100 KiB weights), and maps naturally to the 14-byte input format.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or CPU cost ≥ 719 Ir/item, the hypothesis is disproven.
```
```python
"""Factorization Machine for tabular label tasks (fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes each of the 14 bytes as a categorical with 256 values (ordinal treated same).
Learns: bias w0, per-feature-per-value bias w[f][v], per-feature-per-value embedding v[f][v][k].
Forward: logit = w0 + Σ_f w[f][x_f] + ½ Σ_k [(Σ_f v[f][x_f][k])² - Σ_f v[f][x_f][k]²].
Tuned on last 20% of train.in (grid over k, lr, l2), then retrained on all train.
Exports binary: magic 0x464D3130, d, k, C; float32 w0, w[d*256], v[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES = 600000
BATCH = 64
MAX_EPOCHS = 20
GRID = {
    'k': [2, 4, 8],
    'lr': [0.01, 0.03],
    'l2': [1e-4, 1e-3],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, w, v, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    linear = np.full(n, w0, dtype=np.float32)
    v_sum = np.zeros((n, k), dtype=np.float32)
    v_sq_sum = np.zeros((n, k), dtype=np.float32)
    for f in range(d):
        vals = X[:, f]
        linear += w[f * 256 + vals]
        v_f = v[(f * 256 * k):((f + 1) * 256 * k)].reshape(256, k)
        v_sum += v_f[vals]
        v_sq_sum += v_f[vals] ** 2
    inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
    return linear + inter


def train_fm(X, y, k, lr, l2, epochs, batch_size, rng):
    n, d = X.shape
    w0 = 0.0
    w = np.zeros(d * 256, dtype=np.float32)
    v = rng.uniform(-0.01, 0.01, d * 256 * k).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            logits = fm_forward(Xb, w0, w, v, k)
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            g = (p - yb).astype(np.float32)  # (batch,)
            # gradients
            gw0 = np.mean(g)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for f in range(d):
                vals = Xb[:, f]
                # w gradient
                np.add.at(gw, f * 256 + vals, g)
                gw[f * 256:(f + 1) * 256] /= len(yb)
                # v gradient
                v_f = v[f * 256 * k:(f + 1) * 256 * k].reshape(256, k)
                v_sum_f = np.zeros((len(yb), k), dtype=np.float32)
                for ff in range(d):
                    v_ff = v[ff * 256 * k:(ff + 1) * 256 * k].reshape(256, k)
                    v_sum_f += v_ff[Xb[:, ff]]
                # ∂inter/∂v[f][val][k] = g * (v_sum[k] - v[f][val][k])
                for kk in range(k):
                    diff = v_sum_f[:, kk] - v_f[vals, kk]
                    np.add.at(gv, f * 256 * k + vals * k + kk, g * diff)
                gv[f * 256 * k:(f + 1) * 256 * k] /= len(yb)
            # L2 regularization
            gw += l2 * w
            gv += l2 * v
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= lr * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)
    return w0, w, v


def accuracy(X, y, w0, w, v, k):
    logits = fm_forward(X, w0, w, v, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    best_weights = None
    rng = np.random.default_rng(SEED)

    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))
                w0, w, v = train_fm(X_tr, y_tr, k, lr, l2, epochs, BATCH, rng)
                acc = accuracy(X_tune, y_tune, w0, w, v, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_weights = (w0, w, v)
    print(f"tuning best: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data
    k, lr, l2 = best_params
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, v = train_fm(X, y, k, lr, l2, epochs, BATCH, rng)

    # export
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<Iiii", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, k, C; float32 w0, w[d*256], v[d*256*k]. */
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
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(k * sizeof(float));
    float *v_sq_sum = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < k; kk++) { v_sum[kk] = 0.0f; v_sq_sum[kk] = 0.0f; }

        for (int f = 0; f < d; f++) {
            unsigned char val = xi[f];
            linear += w[f * 256 + val];
            const float *vf = v + (f * 256 + val) * k;
            for (int kk = 0; kk < k; kk++) {
                float vv = vf[kk];
                v_sum[kk] += vv;
                v_sq_sum[kk] += vv * vv;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < k; kk++) inter += 0.5f * (v_sum[kk] * v_sum[kk] - v_sq_sum[kk]);
        float logit = linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(v_sum); free(v_sq_sum);
    return 0;
}
```