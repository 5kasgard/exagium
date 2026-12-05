```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 categorical/ordinal features; pairwise interactions (e.g., education×occupation) are known to boost accuracy. A degree-2 FM with low-rank embeddings captures these efficiently. If dev accuracy does not exceed label-linear's 0.8524, the family is not justified.
```

```python
import json, math, struct, sys
import numpy as np

K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.003, 0.001]
L2_CHOICES = [1e-4, 1e-5]
EPOCHS = 30
BATCH = 64
SEED = 1


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_fm(X, y, d, k, lr, l2, epochs, batch, rng):
    n = X.shape[0]
    W = rng.normal(0, 0.01, size=(d, 256, k + 1)).astype(np.float32)
    w0 = np.float32(0.0)
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_w0 = 0.0
    v_w0 = 0.0
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]
            yb = y[idx]
            bsize = len(idx)

            linear_sum = w0 + np.zeros(bsize, dtype=np.float32)
            emb_sum = np.zeros((bsize, k), dtype=np.float32)
            emb_sq_sum = np.zeros(bsize, dtype=np.float32)
            v_batch = np.zeros((bsize, d, k), dtype=np.float32)
            w_batch = np.zeros((bsize, d), dtype=np.float32)

            for j in range(d):
                vals = xb[:, j]
                param = W[j, vals]
                w_batch[:, j] = param[:, 0]
                v_batch[:, j, :] = param[:, 1:]
                linear_sum += param[:, 0]
                emb_sum += param[:, 1:]
                emb_sq_sum += np.sum(param[:, 1:] ** 2, axis=1)

            score = linear_sum + 0.5 * (np.sum(emb_sum * emb_sum, axis=1) - emb_sq_sum)
            prob = sigmoid(score)
            error = prob - yb

            grad_w0 = np.mean(error)
            grad_w = np.zeros((d, 256), dtype=np.float32)
            grad_v = np.zeros((d, 256, k), dtype=np.float32)

            for j in range(d):
                vals = xb[:, j]
                np.add.at(grad_w[j], vals, error)
                diff = emb_sum - v_batch[:, j, :]
                scaled = error[:, None] * diff
                np.add.at(grad_v[j], vals, scaled)

            grad_w /= bsize
            grad_v /= bsize
            grad_w += l2 * W[:, :, 0]
            grad_v += l2 * W[:, :, 1:]

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (grad_w0 * grad_w0)
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            m_W_lin = m_W[:, :, 0]
            v_W_lin = v_W[:, :, 0]
            m_W_lin = beta1 * m_W_lin + (1 - beta1) * grad_w
            v_W_lin = beta2 * v_W_lin + (1 - beta2) * (grad_w * grad_w)
            m_hat = m_W_lin / (1 - beta1 ** t)
            v_hat = v_W_lin / (1 - beta2 ** t)
            W[:, :, 0] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            m_W_emb = m_W[:, :, 1:]
            v_W_emb = v_W[:, :, 1:]
            m_W_emb = beta1 * m_W_emb + (1 - beta1) * grad_v
            v_W_emb = beta2 * v_W_emb + (1 - beta2) * (grad_v * grad_v)
            m_hat = m_W_emb / (1 - beta1 ** t)
            v_hat = v_W_emb / (1 - beta2 ** t)
            W[:, :, 1:] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return w0, W


def evaluate(X, y, w0, W, d, k):
    n = X.shape[0]
    linear_sum = w0 + np.zeros(n, dtype=np.float32)
    emb_sum = np.zeros((n, k), dtype=np.float32)
    emb_sq_sum = np.zeros(n, dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        param = W[j, vals]
        linear_sum += param[:, 0]
        emb_sum += param[:, 1:]
        emb_sq_sum += np.sum(param[:, 1:] ** 2, axis=1)
    score = linear_sum + 0.5 * (np.sum(emb_sum * emb_sum, axis=1) - emb_sq_sum)
    pred = (score > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]

    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    best_acc = -1.0
    best_params = None
    best_w0 = None
    best_W = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                rng = np.random.default_rng(SEED)
                w0, W = train_fm(X_train, y_train, d, k, lr, l2, EPOCHS, BATCH, rng)
                acc = evaluate(X_val, y_val, w0, W, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_w0 = w0
                    best_W = W.copy()

    k, lr, l2 = best_params
    rng = np.random.default_rng(SEED)
    w0, W = train_fm(X_all, y_all, d, k, lr, l2, EPOCHS, BATCH, rng)

    magic = 0x464D3132
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int d = hd[0];
    int k = hd[1];
    int C = hd[2];
    if (C != 2) { fprintf(stderr, "bad classes\n"); return 3; }
    float *params = (float *)(wb + 16);
    float w0 = params[0];
    float *W = params + 1;
    long expected = 20 + 4L * d * 256 * (k + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear_sum = w0;
        for (int u = 0; u < k; u++) emb_sum[u] = 0.0f;
        float emb_sq_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *w = W + ((long)j * 256 + xi[j]) * (k + 1);
            linear_sum += w[0];
            for (int u = 0; u < k; u++) {
                float v = w[1 + u];
                emb_sum[u] += v;
                emb_sq_sum += v * v;
            }
        }
        float score = linear_sum;
        float dot = 0.0f;
        for (int u = 0; u < k; u++) dot += emb_sum[u] * emb_sum[u];
        score += 0.5f * (dot - emb_sq_sum);
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```