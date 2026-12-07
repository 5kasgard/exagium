```hypothesis
Family: label-mlp-tanh8 (one-hidden-layer MLP with 8 tanh units).
Why: The 8x8 digit pixels have local correlations that a linear model misses. A tiny non-linear layer adds only ~600 FLOPs/item over label-linear but can model interactions. Xavier initialization and Adam on the tuning split (last 20% of train) should yield ~97% dev accuracy.
Failure signal: If dev accuracy stays ≤ 96.5% (below label-mlp16's 97.7% and not clearly above label-linear's 96.1%), the extra non-linearity isn't buying enough.
```
```python
import json, math, struct, sys
import numpy as np

H = 8
SEED = 1
LR = 3e-3
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax_ce_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def evaluate(X, y, mean, std, W1, b1, W2, b2):
    Xn = (X - mean) / std
    h = np.tanh(Xn @ W1 + b1)
    logits = h @ W2 + b2
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all, d = X_all.shape
    C = card["classes"]

    # Tuning split: last 20% in file order
    n_train = int(0.8 * n_all)
    X_tr, y_tr = X_all[:n_train], y_all[:n_train]
    X_tu, y_tu = X_all[n_train:], y_all[n_train:]

    mean = X_tr.mean(axis=0).astype(np.float32)
    std  = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    rng = np.random.default_rng(SEED)
    limit1 = math.sqrt(6.0 / (d + H))
    limit2 = math.sqrt(6.0 / (H + C))

    # --- Training on tuning split with early stopping ---
    X_tr_n = (X_tr - mean) / std
    X_tu_n = (X_tu - mean) / std

    W1 = rng.uniform(-limit1, limit1, (d, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-limit2, limit2, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_acc = -1.0
    best_epoch = 0
    best_weights = None
    patience = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            x = X_tr_n[idx]
            yy = y_tr[idx]
            h_pre = x @ W1 + b1
            h = np.tanh(h_pre)
            logits = h @ W2 + b2
            g = softmax_ce_grad(logits, yy)
            g_W2 = h.T @ g
            g_b2 = g.sum(axis=0)
            g_h = g @ W2.T * (1 - h * h)
            g_W1 = x.T @ g_h
            g_b1 = g_h.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        acc = evaluate(X_tu, y_tu, mean, std, W1, b1, W2, b2)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_weights = [W1.copy(), b1.copy(), W2.copy(), b2.copy()]
            patience = 0
        else:
            patience += 1
        if patience >= PATIENCE:
            break

    # --- Retrain on full data for best_epoch epochs ---
    rng_full = np.random.default_rng(SEED)
    X_all_n = (X_all - mean) / std

    W1 = rng_full.uniform(-limit1, limit1, (d, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng_full.uniform(-limit2, limit2, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng_full.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            x = X_all_n[idx]
            yy = y_all[idx]
            h_pre = x @ W1 + b1
            h = np.tanh(h_pre)
            logits = h @ W2 + b2
            g = softmax_ce_grad(logits, yy)
            g_W2 = h.T @ g
            g_b2 = g.sum(axis=0)
            g_h = g @ W2.T * (1 - h * h)
            g_W1 = x.T @ g_h
            g_b1 = g_h.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # --- Write weights.bin ---
    magic = 0x4D4C5054  # "MLPT"
    out = struct.pack("<I3i", magic, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x4D4C5054) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t*)(wb + 4);
    int d = hd[0], H = hd[1], C = hd[2];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 4 + 12 + (long)d*4*2 + (long)d*H*4 + (long)H*4 + (long)H*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float*)(wb + 16);
    float *std  = mean + d;
    float *W1   = std + d;
    float *b1   = W1 + (long)d * H;
    float *W2   = b1 + H;
    float *b2   = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *h = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < d; j++) sum += x_norm[j] * W1[(long)j * H + u];
            h[u] = tanhf(sum);
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```