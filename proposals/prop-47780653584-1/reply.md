```hypothesis
The new family "label-emb-mlp2" uses position-specific byte embeddings summed into a vector, then two ReLU hidden layers before the output. This architecture can model high-order interactions among the 16 context bytes more flexibly than fixed-order n-grams, while the embeddings provide dense representations that generalize better than sparse counts. With tuned hidden sizes and regularization on the small tinyshakespeare training set (24k examples), it should surpass the 0.5157 accuracy of interpolated modified Kneser-Ney. If dev accuracy remains below 0.51, it indicates that two-layer MLPs still cannot capture the long-range dependencies that Kneser-Ney handles via interpolation and discounting.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning (last 20% of train.in)
GRID = [
    {"E": 32, "H1": 64, "H2": 32, "lr": 3e-3, "l2": 1e-4},
    {"E": 64, "H1": 128, "H2": 64, "lr": 1e-3, "l2": 1e-4},
    {"E": 64, "H1": 64, "H2": 64, "lr": 3e-3, "l2": 1e-4},
    {"E": 128, "H1": 128, "H2": 128, "lr": 1e-3, "l2": 1e-3},
]
SEED = 12345
BATCH = 64
EPOCHS_TUNE = 30
EPOCHS_FULL = 50
PATIENCE = 5  # not used, fixed epochs for determinism

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, E, H1, H2, C, rng):
    # T1: (d, 256, H1)  -- combined embedding * first layer weights
    scale1 = math.sqrt(6.0 / (E + H1))
    T1 = (rng.uniform(-scale1, scale1, (d, 256, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    scale2 = math.sqrt(6.0 / (H1 + H2))
    W2 = (rng.uniform(-scale2, scale2, (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    scale3 = math.sqrt(6.0 / (H2 + C))
    W3 = (rng.uniform(-scale3, scale3, (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return {"T1": T1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

def forward(X, params):
    N = X.shape[0]
    d = X.shape[1]
    H1 = params["b1"].shape[0]
    h1 = np.zeros((N, H1), dtype=np.float32)
    for j in range(d):
        h1 += params["T1"][j][X[:, j]]
    h1 += params["b1"]
    h1 = np.maximum(h1, 0.0)
    h2 = h1 @ params["W2"] + params["b2"]
    h2 = np.maximum(h2, 0.0)
    out = h2 @ params["W3"] + params["b3"]
    return out, h1, h2

def loss_and_grad(X, y, params, l2):
    N = X.shape[0]
    d = X.shape[1]
    H1 = params["b1"].shape[0]
    H2 = params["b2"].shape[0]
    C = params["b3"].shape[0]

    out, h1, h2 = forward(X, params)
    # softmax cross-entropy
    out -= out.max(axis=1, keepdims=True)
    exp_out = np.exp(out)
    probs = exp_out / exp_out.sum(axis=1, keepdims=True)
    log_lik = -np.log(probs[np.arange(N), y] + 1e-12)
    loss = log_lik.mean()
    # L2 regularization
    loss += 0.5 * l2 * (np.sum(params["T1"]**2) + np.sum(params["W2"]**2) + np.sum(params["W3"]**2))

    # gradients
    d_out = probs.copy()
    d_out[np.arange(N), y] -= 1.0
    d_out /= N

    # output layer
    dW3 = h2.T @ d_out + l2 * params["W3"]
    db3 = d_out.sum(axis=0)

    # hidden layer 2
    dh2 = d_out @ params["W3"].T
    dh2 *= (h2 > 0).astype(np.float32)
    dW2 = h1.T @ dh2 + l2 * params["W2"]
    db2 = dh2.sum(axis=0)

    # hidden layer 1
    dh1 = dh2 @ params["W2"].T
    dh1 *= (h1 > 0).astype(np.float32)
    dT1 = np.zeros_like(params["T1"])
    for j in range(d):
        # X[:, j] is (N,) indices 0..255
        # dh1 is (N, H1)
        # we need to accumulate dh1[n, :] into dT1[j, X[n, j], :]
        np.add.at(dT1[j], X[:, j], dh1)
    dT1 += l2 * params["T1"]
    db1 = dh1.sum(axis=0)

    grads = {"T1": dT1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
    return loss, grads

def accuracy(X, y, params):
    out, _, _ = forward(X, params)
    pred = out.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_train, y_train, X_tune, y_tune, cfg, rng):
    d = X_train.shape[1]
    C = len(np.unique(y_train))
    params = init_params(d, cfg["E"], cfg["H1"], cfg["H2"], C, rng)
    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    n = len(X_train)
    best_tune_acc = -1.0
    best_params = None
    for epoch in range(EPOCHS_TUNE):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(Xb, yb, params, cfg["l2"])
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                params[k] -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
        tune_acc = accuracy(X_tune, y_tune, params)
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            # deep copy
            best_params = {k: v.copy() for k, v in params.items()}
    return best_params, best_tune_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X)
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_acc = -1.0
    best_params = None
    for cfg in GRID:
        # use a derived seed for each config to keep determinism across runs
        cfg_rng = np.random.default_rng(SEED + hash(tuple(cfg.items())) % 2**32)
        params, tune_acc = train_model(X_train, y_train, X_tune, y_tune, cfg, cfg_rng)
        if tune_acc > best_acc:
            best_acc = tune_acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    print(f"Best config: {best_cfg}, tune acc: {best_acc:.4f}", file=sys.stderr)
    full_rng = np.random.default_rng(SEED)  # fixed seed for final training
    final_params, _ = train_model(X, y, X_tune, y_tune, best_cfg, full_rng)

    # Pack weights for inference
    # Header: magic, d, H1, H2, C (5 int32)
    H1, H2 = best_cfg["H1"], best_cfg["H2"]
    magic = 0x454D4232  # "EMB2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # T1: (d, 256, H1) float32
    T1_bytes = final_params["T1"].astype("<f4").tobytes()
    b1_bytes = final_params["b1"].astype("<f4").tobytes()
    W2_bytes = final_params["W2"].astype("<f4").tobytes()
    b2_bytes = final_params["b2"].astype("<f4").tobytes()
    W3_bytes = final_params["W3"].astype("<f4").tobytes()
    b3_bytes = final_params["b3"].astype("<f4").tobytes()
    out = header + T1_bytes + b1_bytes + W2_bytes + b2_bytes + W3_bytes + b3_bytes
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
    if (nw < 20 || hd[0] != 0x454D4232) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *T1 = p; p += d * 256 * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *out = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h1 = b1 + sum_j T1[j][xi[j]]
        memcpy(h1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // h2 = b2 + h1 @ W2
        memcpy(h2, b2, sizeof(float) * H2);
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // out = b3 + h2 @ W3
        memcpy(out, b3, sizeof(float) * C);
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) out[c] += hv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out[c] > out[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h1); free(h2); free(out);
    if (x) free(x);
    free(hd);
    return 0;
}
```