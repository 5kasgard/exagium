```hypothesis
Family: label-fm (Factorization Machine). Adult data has 14 categorical/ordinal features with many values; FM captures pairwise interactions via low-rank embeddings, improving over linear models while staying fast (O(d·K) per item). With K=8 it adds only ~112 multiply-adds per item. If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 50
TUNE_EPOCHS = 30

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def train_fm(X, y, d, K, lr, L2, seed, epochs):
    rng = np.random.default_rng(seed)
    n = len(X)
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]

            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)
            V_xb = V[np.arange(d), xb.T].transpose(1,0,2)
            sum_V = np.sum(V_xb, axis=1)
            sum_V2 = np.sum(V_xb**2, axis=1)
            interaction = 0.5 * np.sum(sum_V**2 - sum_V2, axis=1)
            logits = linear + interaction

            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yb

            g_w0 = np.mean(grad)
            g_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(g_w[j], xb[:, j], grad)
            g_w /= len(xb)
            g_w += L2 * w

            g_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                V_j = V_xb[:, j, :]
                factor = grad[:, None] * (sum_V - V_j)
                for f in range(K):
                    np.add.at(g_V[j, :, f], vals, factor[:, f])
            g_V /= len(xb)
            g_V += L2 * V

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    return w0, w, V

def evaluate(model, X, y, d, K):
    w0, w, V = model
    linear = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    V_xb = V[np.arange(d), X.T].transpose(1,0,2)
    sum_V = np.sum(V_xb, axis=1)
    sum_V2 = np.sum(V_xb**2, axis=1)
    interaction = 0.5 * np.sum(sum_V**2 - sum_V2, axis=1)
    logits = linear + interaction
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def write_weights(path, model, d, K, C):
    w0, w, V = model
    magic = 0x464D3130
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", magic, d, K, C))
        f.write(struct.pack("<f", w0))
        f.write(w.astype("<f4").tobytes())
        f.write(V.astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    n = len(X)
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    for K in (4, 8, 16):
        for lr in (1e-3, 3e-3):
            for L2 in (1e-4, 1e-5):
                model = train_fm(X_train, y_train, d, K, lr, L2, SEED, TUNE_EPOCHS)
                acc = evaluate(model, X_tune, y_tune, d, K)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, lr, L2)

    K, lr, L2 = best_params
    final_model = train_fm(X, y, d, K, lr, L2, SEED, MAX_EPOCHS)
    write_weights(sys.argv[4], final_model, d, K, C)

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = *w0;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *w_j = w + (long)j * 256;
            linear += w_j[v];
            const float *V_j = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = V_j[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            float sv = sum_V[f];
            interaction += 0.5f * (sv * sv - sum_V2[f]);
        }
        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```