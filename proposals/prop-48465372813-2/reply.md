```hypothesis
We propose a Factorization Machine (FM) with embedding size 8. FM efficiently captures pairwise feature interactions (crucial for tabular data like Adult) via dot products of latent vectors, while keeping inference fast (O(d·k) per item). Trained with Adam on logistic loss, hyperparameters chosen on the tuning split. Expected to beat label-linear (0.8524) by modeling interactions; if dev accuracy ≤0.8524 or inference cost exceeds ~2000 Ir/item, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, d, k, lr, l2, batch_size, epochs, rng):
    n = X.shape[0]
    bias = np.float32(0.0)
    lin = np.zeros(d * 256, dtype=np.float32)
    emb = rng.uniform(-0.01, 0.01, (d * 256, k)).astype(np.float32)
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            xb = X[idx]; yb = y[idx]
            bs = xb.shape[0]
            logits = np.full(bs, bias, dtype=np.float32)
            V = np.zeros((bs, k), dtype=np.float32)
            sq_norm = np.zeros(bs, dtype=np.float32)
            for j in range(d):
                cats = xb[:, j]
                indices = j * 256 + cats
                logits += lin[indices]
                V += emb[indices]
                sq_norm += np.sum(emb[indices] ** 2, axis=1)
            logits += 0.5 * (np.sum(V ** 2, axis=1) - sq_norm)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yb
            g_bias = np.sum(grad)
            g_lin = np.zeros_like(lin)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                cats = xb[:, j]
                indices = j * 256 + cats
                np.add.at(g_lin, indices, grad)
                for i in range(bs):
                    idx_emb = indices[i]
                    g_emb[idx_emb] += grad[i] * (V[i] - emb[idx_emb])
            g_lin += l2 * lin
            g_emb += l2 * emb
            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            lin -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + eps)
    return bias, lin, emb

def evaluate(X, y, d, k, bias, lin, emb):
    n = X.shape[0]
    logits = np.full(n, bias, dtype=np.float32)
    V = np.zeros((n, k), dtype=np.float32)
    sq_norm = np.zeros(n, dtype=np.float32)
    for j in range(d):
        cats = X[:, j]
        indices = j * 256 + cats
        logits += lin[indices]
        V += emb[indices]
        sq_norm += np.sum(emb[indices] ** 2, axis=1)
    logits += 0.5 * (np.sum(V ** 2, axis=1) - sq_norm)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_model = None
    configs = [
        {"k": 4, "lr": 0.01, "l2": 1e-4, "batch": 256, "epochs": 20},
        {"k": 8, "lr": 0.01, "l2": 1e-4, "batch": 256, "epochs": 20},
        {"k": 8, "lr": 0.005, "l2": 1e-3, "batch": 512, "epochs": 20},
        {"k": 16, "lr": 0.005, "l2": 1e-4, "batch": 256, "epochs": 15},
    ]
    for cfg in configs:
        cfg_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        bias, lin, emb = train_fm(X_train, y_train, d, cfg["k"], cfg["lr"], cfg["l2"], cfg["batch"], cfg["epochs"], cfg_rng)
        acc = evaluate(X_val, y_val, d, cfg["k"], bias, lin, emb)
        if acc > best_acc:
            best_acc = acc
            best_params = cfg
            best_model = (bias, lin, emb)
    print(f"Best config: {best_params}, val acc: {best_acc}", file=sys.stderr)
    full_rng = np.random.default_rng(SEED + 12345)
    bias, lin, emb = train_fm(X, y, d, best_params["k"], best_params["lr"], best_params["l2"], best_params["batch"], best_params["epochs"], full_rng)
    k = best_params["k"]
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += lin.astype(np.float32).tobytes()
    out += emb.astype(np.float32).tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    float *bias = (float *)(wb + 16);
    float *lin = (float *)(wb + 20);
    float *emb = (float *)(wb + 20 + 4L * d * 256);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *V = malloc(k * sizeof(float));
    if (!V) { fprintf(stderr, "malloc failed\n"); exit(3); }
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = *bias;
        for (int f = 0; f < k; f++) V[f] = 0.0f;
        float sq_norm = 0.0f;
        for (int j = 0; j < d; j++) {
            int cat = xi[j];
            int idx = j * 256 + cat;
            logit += lin[idx];
            float *e = emb + (long)idx * k;
            for (int f = 0; f < k; f++) {
                V[f] += e[f];
                sq_norm += e[f] * e[f];
            }
        }
        float V_sq = 0.0f;
        for (int f = 0; f < k; f++) V_sq += V[f] * V[f];
        logit += 0.5f * (V_sq - sq_norm);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(V);
    return 0;
}
```