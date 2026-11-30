```hypothesis
Family: label-fm (factorization machine). It adds low-rank pairwise interactions to a linear model, which are known to boost accuracy on tabular data with categorical features (e.g., education × occupation). Inference cost is O(d·k) with k=2–4, only slightly above linear. If dev accuracy ≤ 0.8524 (linear) or instructions/item > 2000, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning (last 20% of train.in in file order)
K_CHOICES = [2, 4]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
EPOCH_CHOICES = [10, 20]
BATCH = 64
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, d, k, lr, l2, epochs, batch, seed):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    w0 = 0.0
    w = np.zeros(d * 256, dtype=np.float32)
    v = rng.normal(0, 0.01, size=(d * 256, k)).astype(np.float32)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            indices = xb + np.arange(d) * 256  # (batch, d)

            linear = w0 + np.sum(w[indices], axis=1)
            emb = v[indices]                     # (batch, d, k)
            sum_emb = np.sum(emb, axis=1)        # (batch, k)
            sum_emb_sq = np.sum(emb ** 2, axis=1)
            interaction = 0.5 * np.sum(sum_emb ** 2 - sum_emb_sq, axis=1)
            logit = linear + interaction
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32)  # (batch,)

            g_w0 = np.mean(grad_logit)
            g_w = np.zeros_like(w)
            np.add.at(g_w, indices.ravel(), np.repeat(grad_logit, d) / batch)

            grad_logit_ = grad_logit[:, None, None]
            g_v_sample = grad_logit_ * (sum_emb[:, None, :] - emb)  # (batch, d, k)
            g_v = np.zeros_like(v)
            np.add.at(g_v, indices.ravel(), g_v_sample.reshape(-1, k) / batch)

            g_w += l2 * w
            g_v += l2 * v

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= lr * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    return w0, w, v

def evaluate_fm(X, y, w0, w, v, d, k):
    indices = X + np.arange(d) * 256
    linear = w0 + np.sum(w[indices], axis=1)
    emb = v[indices]
    sum_emb = np.sum(emb, axis=1)
    sum_emb_sq = np.sum(emb ** 2, axis=1)
    interaction = 0.5 * np.sum(sum_emb ** 2 - sum_emb_sq, axis=1)
    logit = linear + interaction
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_params = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                for epochs in EPOCH_CHOICES:
                    w0, w, v = train_fm(X_train, y_train, d, k, lr, l2, epochs, BATCH, SEED)
                    acc = evaluate_fm(X_tune, y_tune, w0, w, v, d, k)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (k, lr, l2, epochs)

    k, lr, l2, epochs = best_params
    w0, w, v = train_fm(X, y, d, k, lr, l2, epochs, BATCH, SEED)

    # Write weights.bin: magic, d, k, C=1, then w0, w, v as float32 little-endian
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4I", magic, d, k, 1)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype(np.float32).tobytes()
    out += v.astype(np.float32).tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 1) { fprintf(stderr, "expected C=1\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float linear = *w0;
        for (int f = 0; f < k; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear += w[idx];
            const float *v_ptr = v + (long)idx * k;
            for (int f = 0; f < k; f++) {
                float val = v_ptr[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < k; f++) {
            interaction += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }
        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```