```hypothesis
Factorization Machine (FM) with low-rank embeddings for pairwise interactions.
Adult income prediction benefits from feature interactions (e.g., education × occupation).
FM captures these with O(d·k) parameters and inference cost (d=14, k=8).
If dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ label-linear (719), the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid and training settings
SEED = 42
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03, 0.1]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_GRID = 10
MAX_EPOCHS_FULL = 50


def read_records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4 : i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_recs = read_records(sys.argv[2])
    y_recs = read_records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]

    # Last 20% for validation (file order)
    val_size = n // 5
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    def train_fm(X, y, k, lr, epochs, rng):
        bias = np.float32(0.0)
        linear = np.zeros((d, 256), dtype=np.float32)
        emb = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)

        # Adam state
        m_bias, v_bias = 0.0, 0.0
        m_lin = np.zeros_like(linear)
        v_lin = np.zeros_like(linear)
        m_emb = np.zeros_like(emb)
        v_emb = np.zeros_like(emb)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0

        n_train = X.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s : s + BATCH]
                xb = X[idx]
                yb = y[idx]
                bsz = xb.shape[0]

                # Forward
                sum_emb = np.zeros((bsz, k), dtype=np.float32)
                sq_emb = np.zeros((bsz, k), dtype=np.float32)
                linear_part = np.full(bsz, bias, dtype=np.float32)
                for j in range(d):
                    vals = xb[:, j]
                    linear_part += linear[j, vals]
                    e = emb[j, vals, :]
                    sum_emb += e
                    sq_emb += e * e
                interaction = 0.5 * np.sum(sum_emb * sum_emb - sq_emb, axis=1)
                scores = linear_part + interaction
                p = 1.0 / (1.0 + np.exp(-scores))
                grad = (p - yb).astype(np.float32)

                # Backward
                g_bias = np.sum(grad)
                g_linear = np.zeros_like(linear)
                g_emb = np.zeros_like(emb)
                for j in range(d):
                    vals = xb[:, j]
                    # Linear gradients via bincount
                    np.add.at(g_linear[j], vals, grad)
                    # Embedding gradients
                    e = emb[j, vals, :]
                    diff = sum_emb - e
                    for f in range(k):
                        np.add.at(g_emb[j, :, f], vals, grad * diff[:, f])

                # L2 regularization
                g_bias += L2 * bias
                g_linear += L2 * linear
                g_emb += L2 * emb

                # Adam update
                t += 1
                m_bias = beta1 * m_bias + (1 - beta1) * g_bias
                v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
                bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)

                m_lin = beta1 * m_lin + (1 - beta1) * g_linear
                v_lin = beta2 * v_lin + (1 - beta2) * g_linear * g_linear
                linear -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)

                m_emb = beta1 * m_emb + (1 - beta1) * g_emb
                v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
                emb -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + eps)

        return bias, linear, emb

    def evaluate(bias, linear, emb, X, y):
        n = X.shape[0]
        scores = np.zeros(n, dtype=np.float32)
        for i in range(n):
            s = bias
            sum_e = np.zeros(emb.shape[2], dtype=np.float32)
            sq_e = np.zeros(emb.shape[2], dtype=np.float32)
            for j in range(d):
                val = X[i, j]
                s += linear[j, val]
                e = emb[j, val, :]
                sum_e += e
                sq_e += e * e
            interaction = 0.5 * np.sum(sum_e * sum_e - sq_e)
            scores[i] = s + interaction
        preds = (scores > 0).astype(np.int64)
        return np.mean(preds == y)

    # Grid search on validation split
    best_acc = -1.0
    best_k, best_lr = K_CHOICES[0], LR_CHOICES[0]
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            bias, linear, emb = train_fm(X_train, y_train, k, lr, MAX_EPOCHS_GRID, rng)
            acc = evaluate(bias, linear, emb, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_k, best_lr = k, lr

    # Retrain on full data
    bias, linear, emb = train_fm(X, y, best_k, best_lr, MAX_EPOCHS_FULL, rng)

    # Write weights.bin
    magic = 0x464D464D  # 'FMFM'
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", bias)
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wbuf;
    if (nw < 16 || hdr[0] != 0x464D464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], k = hdr[2], C = hdr[3];
    if (d != 14 || C != 2 || k <= 0 || k > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * k * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *bias = (float *)(wbuf + 16);
    float *linear = (float *)(wbuf + 20);
    float *emb = (float *)(wbuf + 20 + (long)d * 256 * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = *bias;
        float sum_emb[16] = {0};
        float sq_emb[16] = {0};

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            score += linear[(long)j * 256 + val];
            float *emb_ptr = emb + ((long)j * 256 + val) * k;
            for (int f = 0; f < k; f++) {
                float v = emb_ptr[f];
                sum_emb[f] += v;
                sq_emb[f] += v * v;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_emb[f] * sum_emb[f] - sq_emb[f]);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```