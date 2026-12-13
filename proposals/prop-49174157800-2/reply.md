```hypothesis
We propose a Factorization Machine (label-fm) with low-rank embeddings (K=8). It captures pairwise feature interactions crucial for tabular data like Adult, while inference remains O(d*K) per item. It should beat label-linear (0.8524) on dev accuracy. If it fails to improve, interactions are not beneficial or the model overfits the tuning split.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
TUNING_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_tuning(X, y, frac):
    n = X.shape[0]
    cut = int(n * (1 - frac))
    return X[:cut], y[:cut], X[cut:], y[cut:]

def fm_forward(X, bias, W, E, K):
    n, d = X.shape
    linear = np.zeros(n, dtype=np.float32)
    sum_emb = np.zeros((n, K), dtype=np.float32)
    sum_emb_sq = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        linear += W[j * 256 + vals]
        for f in range(K):
            emb = E[(j * 256 + vals) * K + f]
            sum_emb[:, f] += emb
            sum_emb_sq[:, f] += emb * emb
    interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return bias + linear + interaction

def train_fm(X, y, K, lr, l2, batch, epochs, rng):
    n, d = X.shape
    bias = 0.0
    W = rng.normal(0, 0.01, d * 256).astype(np.float32)
    E = rng.normal(0, 0.01, d * 256 * K).astype(np.float32)
    m_bias, v_bias = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # forward
            logits = fm_forward(xb, bias, W, E, K)
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32) / bsz
            # gradients
            g_bias = grad.sum()
            g_W = np.zeros_like(W)
            g_E = np.zeros_like(E)
            sum_emb = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                g_W[j * 256 + vals] += grad
                for f in range(K):
                    emb = E[(j * 256 + vals) * K + f]
                    sum_emb[:, f] += emb
            for j in range(d):
                vals = xb[:, j]
                for f in range(K):
                    emb = E[(j * 256 + vals) * K + f]
                    g_E[(j * 256 + vals) * K + f] += grad * (sum_emb[:, f] - emb)
            # L2
            g_W += l2 * W
            g_E += l2 * E
            # Adam updates
            t += 1
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= lr * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            m_W = 0.9 * m_W + 0.1 * g_W
            v_W = 0.999 * v_W + 0.001 * g_W * g_W
            W -= lr * (m_W / (1 - 0.9 ** t)) / (np.sqrt(v_W / (1 - 0.999 ** t)) + 1e-8)
            m_E = 0.9 * m_E + 0.1 * g_E
            v_E = 0.999 * v_E + 0.001 * g_E * g_E
            E -= lr * (m_E / (1 - 0.9 ** t)) / (np.sqrt(v_E / (1 - 0.999 ** t)) + 1e-8)
    return bias, W, E

def eval_acc(X, y, bias, W, E, K):
    logits = fm_forward(X, bias, W, E, K)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    # split tuning
    X_tr, y_tr, X_val, y_val = split_train_tuning(X, y, TUNING_FRAC)
    # hyperparameter grid
    best_acc = -1
    best_params = None
    for K in [4, 8, 16]:
        for lr in [1e-3, 3e-3]:
            for l2 in [1e-4, 1e-5]:
                for epochs in [30, 50]:
                    bias, W, E = train_fm(X_tr, y_tr, K, lr, l2, 64, epochs, np.random.default_rng(SEED))
                    acc = eval_acc(X_val, y_val, bias, W, E, K)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (K, lr, l2, epochs)
    print(f"Best tuning acc: {best_acc:.4f} params: {best_params}", file=sys.stderr)
    K, lr, l2, epochs = best_params
    # retrain on full data
    bias, W, E = train_fm(X, y, K, lr, l2, 64, epochs, np.random.default_rng(SEED))
    # save weights
    magic = 0x464D3231  # "FM21"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *E = W + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = bias;
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            logit += W[j * 256 + val];
            const float *emb = E + ((long)j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float e = emb[f];
                sum_emb[f] += e;
                sum_emb_sq[f] += e * e;
            }
        }
        for (int f = 0; f < K; f++) logit += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```