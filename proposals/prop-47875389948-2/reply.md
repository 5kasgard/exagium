```hypothesis
Factorization machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where combinations of categorical features (e.g., education × occupation) strongly predict income. With a small embedding dimension (k=8), FM adds only O(d·k) inference cost per item, staying near linear-model speed while modeling interactions. If dev accuracy does not exceed label-linear (0.8524) or inference cost grows significantly, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen after tuning on last 20% of train.in)
K_CHOICES = [4, 8, 16]
LR = 0.01
BATCH = 64
EPOCHS_TUNE = 5
EPOCHS_FULL = 20
L2 = 1e-4
SEED = 1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(logits, y):
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()


def train_fm(X, y, k, epochs, lr, batch, l2, rng, init_params=None):
    n, d = X.shape
    if init_params is None:
        w0 = np.float32(0.0)
        w = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
        v = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)
    else:
        w0, w, v = init_params

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    idx = np.arange(n)
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, batch):
            bidx = idx[s:s + batch]
            xb = X[bidx]          # (B, d)
            yb = y[bidx]          # (B,)
            B = xb.shape[0]

            # Forward
            # linear term
            linear = w0 + w[np.arange(d), xb.T].sum(axis=0)   # (B,)
            # interaction term
            v_batch = v[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, k)
            sum_v = v_batch.sum(axis=1)                 # (B, k)
            sum_v_sq = (v_batch ** 2).sum(axis=1)       # (B, k)
            interaction = 0.5 * ((sum_v ** 2 - sum_v_sq).sum(axis=1))  # (B,)
            logits = linear + interaction               # (B,)

            # Loss gradient (binary cross-entropy)
            sig = 1.0 / (1.0 + np.exp(-logits))
            err = sig - yb                               # (B,)

            # Gradients
            grad_w0 = err.mean()
            grad_w = np.zeros_like(w)
            grad_v = np.zeros_like(v)

            # Linear weights gradient
            for j in range(d):
                np.add.at(grad_w[j], xb[:, j], err)

            # Embedding gradients
            for j in range(d):
                delta = err[:, None] * (sum_v - v_batch[:, j, :])   # (B, k)
                np.add.at(grad_v[j], xb[:, j], delta)

            # L2 regularization
            grad_w += l2 * w
            grad_v += l2 * v

            # Adam updates
            t += 1
            # w0
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * grad_w0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * grad_w0 * grad_w0
            m_w0_hat = m_w0 / (1 - BETA1 ** t)
            v_w0_hat = v_w0 / (1 - BETA2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + EPS)

            # w
            m_w = BETA1 * m_w + (1 - BETA1) * grad_w
            v_w = BETA2 * v_w + (1 - BETA2) * grad_w * grad_w
            m_w_hat = m_w / (1 - BETA1 ** t)
            v_w_hat = v_w / (1 - BETA2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + EPS)

            # v
            m_v = BETA1 * m_v + (1 - BETA1) * grad_v
            v_v = BETA2 * v_v + (1 - BETA2) * grad_v * grad_v
            m_v_hat = m_v / (1 - BETA1 ** t)
            v_v_hat = v_v / (1 - BETA2 ** t)
            v -= lr * m_v_hat / (np.sqrt(v_v_hat) + EPS)

    return w0, w, v


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Tuning split: last 20% in file order
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_k = K_CHOICES[0]
    best_acc = -1.0
    for k in K_CHOICES:
        w0, w, v = train_fm(X_tr, y_tr, k, EPOCHS_TUNE, LR, BATCH, L2, rng)
        # Validation forward
        linear = w0 + w[np.arange(d), X_val.T].sum(axis=0)
        v_batch = v[np.arange(d), X_val.T].transpose(1, 0, 2)
        sum_v = v_batch.sum(axis=1)
        sum_v_sq = (v_batch ** 2).sum(axis=1)
        interaction = 0.5 * ((sum_v ** 2 - sum_v_sq).sum(axis=1))
        logits = linear + interaction
        acc = accuracy(logits, y_val)
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # Retrain on full data with best_k
    w0, w, v = train_fm(X, y, best_k, EPOCHS_FULL, LR, BATCH, L2, rng)

    # Save weights: magic, d, k, C; w0; w[d][256]; v[d][256][k]
    magic = 0x464D4C31  # 'FML1'
    C = 2
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);   // after magic,d,k,C
    float w0 = *p++;
    const float *w = p; p += (long)d * 256;
    const float *v = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = w0;
        for (int j = 0; j < d; j++) score += w[j * 256 + xi[j]];

        memset(sum_v, 0, k * sizeof(float));
        memset(sum_v_sq, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *vj = v + ((long)j * 256 + xi[j]) * k;
            for (int kk = 0; kk < k; kk++) {
                float val = vj[kk];
                sum_v[kk] += val;
                sum_v_sq[kk] += val * val;
            }
        }
        for (int kk = 0; kk < k; kk++) {
            score += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v_sq[kk]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```