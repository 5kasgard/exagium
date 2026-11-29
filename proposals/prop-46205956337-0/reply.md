```hypothesis
We propose a Factorization Machine family "label-fm". FMs model pairwise feature interactions via low-rank embeddings, which is crucial for tabular data like Adult where interactions (e.g., education×occupation) matter. With 14 features each quantized to 256 bins, an FM with embedding size k=8 has ~32K parameters, trains fast with Adam, and inference is O(d·k) ~ 112 ops/item. We expect it to beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower cost. If dev accuracy ≤0.8524 or instructions per item exceed label-linear by >2×, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning on last 20% of train.in
GRID = [
    {"k": 4, "lr": 0.01, "l2": 1e-4, "epochs": 10},
    {"k": 4, "lr": 0.01, "l2": 1e-3, "epochs": 10},
    {"k": 4, "lr": 0.03, "l2": 1e-4, "epochs": 10},
    {"k": 4, "lr": 0.03, "l2": 1e-3, "epochs": 10},
    {"k": 8, "lr": 0.01, "l2": 1e-4, "epochs": 10},
    {"k": 8, "lr": 0.01, "l2": 1e-3, "epochs": 10},
    {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 10},
    {"k": 8, "lr": 0.03, "l2": 1e-3, "epochs": 10},
    {"k": 16, "lr": 0.01, "l2": 1e-4, "epochs": 10},
    {"k": 16, "lr": 0.01, "l2": 1e-3, "epochs": 10},
    {"k": 16, "lr": 0.03, "l2": 1e-4, "epochs": 10},
    {"k": 16, "lr": 0.03, "l2": 1e-3, "epochs": 10},
]
BASE_SEED = 42
BATCH_SIZE = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, k, lr, l2, epochs, batch_size, seed):
    """Train FM on given data, return (w0, W, V). X is (n, d) uint8, y is (n,) int64."""
    n, d = X.shape
    max_cat = 256
    rng = np.random.default_rng(seed)
    # Initialize parameters
    w0 = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, max_cat)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, max_cat, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]
            # Forward
            # Linear part: w0 + sum_j W[j, xb[:, j]]
            linear = w0 + np.sum(W[np.arange(d), xb.T], axis=0)  # (b,)
            # Interaction part
            # sum_v = sum_j V[j, xb[:, j], :]  -> (b, k)
            sum_v = np.sum(V[np.arange(d), xb.T, :], axis=0)      # (b, k)
            # sum_v_sq = sum_j V[j, xb[:, j], :]^2
            sum_v_sq = np.sum(V[np.arange(d), xb.T, :]**2, axis=0)  # (b, k)
            interaction = 0.5 * np.sum(sum_v**2 - sum_v_sq, axis=1)  # (b,)
            logit = linear + interaction
            prob = sigmoid(logit)
            # Loss gradient wrt logit
            grad_logit = (prob - yb).astype(np.float32)  # (b,)
            # Gradients
            # w0
            g_w0 = np.mean(grad_logit)
            # W: for each feature j, gradient at category xb[i, j] is grad_logit[i]
            g_W = np.zeros_like(W)
            for j in range(d):
                cats = xb[:, j]
                np.add.at(g_W[j], cats, grad_logit)
            g_W /= b
            g_W += l2 * W
            # V: for each feature j, gradient at category xb[i, j] is grad_logit[i] * (sum_v[i] - V[j, xb[i, j]])
            g_V = np.zeros_like(V)
            for j in range(d):
                cats = xb[:, j]
                # For each sample i, the term is grad_logit[i] * (sum_v[i] - V[j, cats[i]])
                # We can accumulate by looping over samples (b is small)
                for i in range(b):
                    c = cats[i]
                    g_V[j, c] += grad_logit[i] * (sum_v[i] - V[j, c])
            g_V /= b
            g_V += l2 * V
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1**t)
            v_w0_hat = v_w0 / (1 - beta2**t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            m_W_hat = m_W / (1 - beta1**t)
            v_W_hat = v_W / (1 - beta2**t)
            W -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1**t)
            v_V_hat = v_V / (1 - beta2**t)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)
    return w0, W, V

def eval_fm(X, y, w0, W, V):
    n, d = X.shape
    k = V.shape[2]
    # Linear
    linear = w0 + np.sum(W[np.arange(d), X.T], axis=0)
    # Interaction
    sum_v = np.sum(V[np.arange(d), X.T, :], axis=0)
    sum_v_sq = np.sum(V[np.arange(d), X.T, :]**2, axis=0)
    interaction = 0.5 * np.sum(sum_v**2 - sum_v_sq, axis=1)
    logit = linear + interaction
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for i, cfg in enumerate(GRID):
        seed = BASE_SEED + i
        epochs = min(cfg["epochs"], math.ceil(SAMPLES / train_X.shape[0]), MAX_EPOCHS)
        w0, W, V = train_fm(train_X, train_y, cfg["k"], cfg["lr"], cfg["l2"], epochs, BATCH_SIZE, seed)
        acc = eval_fm(val_X, val_y, w0, W, V)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (w0, W, V)

    # Retrain on full data with best config
    seed = BASE_SEED + 1000
    epochs = min(best_cfg["epochs"], math.ceil(SAMPLES / n), MAX_EPOCHS)
    w0, W, V = train_fm(X, y, best_cfg["k"], best_cfg["lr"], best_cfg["l2"], epochs, BATCH_SIZE, seed)

    # Write weights.bin
    # Header: magic, d, max_cat, k, C (all int32)
    magic = 0x464D3130  # "FM10"
    max_cat = 256
    k = best_cfg["k"]
    C = card["classes"]
    header = struct.pack("<5i", magic, d, max_cat, k, C)
    # Floats: w0 (1), W (d*max_cat), V (d*max_cat*k)
    floats = np.concatenate([
        np.array([w0], dtype=np.float32),
        W.ravel(),
        V.ravel()
    ])
    # Ensure little-endian
    floats = floats.astype("<f4")
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(floats.tobytes())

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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], max_cat = hd[2], k = hd[3], C = hd[4];
    if (d != 14 || max_cat != 256 || C != 2 || k <= 0 || k > 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected_floats = 1L + (long)d * max_cat + (long)d * max_cat * k;
    long expected_bytes = 20 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *params = (const float *)(wb + 20);
    const float w0 = params[0];
    const float *W = params + 1;
    const float *V = params + 1 + (long)d * max_cat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(k * sizeof(float));
    float *sum_v_sq = (float *)malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float linear = w0;
        for (int l = 0; l < k; l++) { sum_v[l] = 0.0f; sum_v_sq[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char cat = xi[j];
            linear += W[(long)j * max_cat + cat];
            const float *v = V + ((long)j * max_cat + cat) * k;
            for (int l = 0; l < k; l++) {
                float vjl = v[l];
                sum_v[l] += vjl;
                sum_v_sq[l] += vjl * vjl;
            }
        }
        float interaction = 0.0f;
        for (int l = 0; l < k; l++) {
            float sv = sum_v[l];
            interaction += sv * sv - sum_v_sq[l];
        }
        interaction *= 0.5f;
        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    free(sum_v_sq);
    return 0;
}
```