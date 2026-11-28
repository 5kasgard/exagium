```hypothesis
label-pca-linear: Center pixels, project to top K PCA components (K chosen on tuning split), then linear classifier.
Exploits spatial correlations in 8x8 digits; should beat label-linear (0.9613) with ~1200 mul-adds/item.
Fails if dev accuracy ≤0.9613 or Ir/item >8000.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [8, 10, 12, 14, 16, 20, 24, 32]
MAGIC = 0x5043414C  # 'PCAL'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_linear(Z, y, C, rng, epochs):
    n, K = Z.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def eval_linear(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    n_train = int(0.8 * n)
    train_idx = np.arange(n_train)
    tune_idx = np.arange(n_train, n)

    mean_train = X[train_idx].mean(axis=0).astype(np.float32)
    X_train_c = X[train_idx] - mean_train
    X_tune_c = X[tune_idx] - mean_train

    U, S, Vt = np.linalg.svd(X_train_c, full_matrices=False)
    V = Vt.T  # d x d

    best_K, best_acc = K_CANDIDATES[0], -1.0
    for K in K_CANDIDATES:
        if K > d: continue
        V_k = V[:, :K]
        Z_train = X_train_c @ V_k
        Z_tune = X_tune_c @ V_k
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
        W, b = train_linear(Z_train, y[train_idx], C, rng, epochs)
        acc = eval_linear(Z_tune, y[tune_idx], W, b)
        if acc > best_acc:
            best_acc, best_K = acc, K

    mean_all = X.mean(axis=0).astype(np.float32)
    X_all_c = X - mean_all
    U, S, Vt = np.linalg.svd(X_all_c, full_matrices=False)
    V_all = Vt.T
    V_best = V_all[:, :best_K]
    Z_all = X_all_c @ V_best
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_final, b_final = train_linear(Z_all, y, C, rng, epochs)

    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += mean_all.astype("<f4").tobytes()
    out += V_best.T.astype("<f4").tobytes()  # column-major
    out += W_final.astype("<f4").tobytes()   # row-major K x C
    out += b_final.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x5043414C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K <= 0 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (d + d * K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *V = mean + d;                 // d*K, column-major: V[j + k*d]
    const float *W = V + d * K;                // K*C, row-major:    W[k*C + c]
    const float *b = W + K * C;                // C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * K);
    float *s = malloc(sizeof(float) * C);
    float *xc = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xc[j] = (float)xi[j] - mean[j];
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += xc[j] * V[j + (long)kk * d];
            z[kk] = sum;
        }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int kk = 0; kk < K; kk++) {
            float zk = z[kk];
            for (int c = 0; c < C; c++) s[c] += zk * W[(long)kk * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```