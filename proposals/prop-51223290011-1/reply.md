```hypothesis
Family: label-dct (DCT features + linear classifier). The sinusoidal signal concentrates energy in few low-frequency DCT coefficients; anomalies (spike, level shift, frequency change) perturb specific coefficients in a linearly separable way. A linear model on the first K DCT coefficients of template-subtracted windows should outperform per-byte linear model. If dev accuracy does not exceed label-linear by at least 1%, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_K = [8, 16, 24, 32]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct_matrix(n):
    M = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        scale = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            M[k, i] = scale * math.cos(math.pi / n * (i + 0.5) * k)
    return M

def logistic_regression(Z, y, C, epochs, rng):
    n, K = Z.shape
    W = np.zeros((K, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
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
            grad_logits = probs / len(yy)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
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

def accuracy(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]
    assert d == 64 and C == 2

    # Template from normal class (0) only
    normal_mask = (y == 0)
    template = X_bytes[normal_mask].mean(axis=0).astype(np.float32)

    # Center data
    X_centered = X_bytes.astype(np.float32) - template

    # DCT matrix
    M = dct_matrix(d)

    # Project all data
    Z_all = X_centered @ M.T

    # Validation split: last 20%
    val_size = n // 5
    train_idx = slice(0, n - val_size)
    val_idx = slice(n - val_size, n)

    best_K = CANDIDATE_K[0]
    best_acc = -1.0
    for K in CANDIDATE_K:
        Z_train = Z_all[train_idx, :K]
        Z_val = Z_all[val_idx, :K]
        y_train = y[train_idx]
        y_val = y[val_idx]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train)))
        rng_k = np.random.default_rng(SEED)
        W, b = logistic_regression(Z_train, y_train, C, epochs, rng_k)
        acc = accuracy(Z_val, y_val, W, b)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    # Retrain on all data with best_K
    Z_train_full = Z_all[:, :best_K]
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_full = np.random.default_rng(SEED)
    W_final, b_final = logistic_regression(Z_train_full, y, C, epochs_full, rng_full)

    proj = M[:best_K, :].astype(np.float32)

    magic = 0x44435401
    header = struct.pack("<4i", magic, d, best_K, C)
    out = header
    out += template.tobytes()
    out += proj.tobytes()
    out += W_final.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44435401) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights: invalid dimensions\n"); return 3; }
    long expected = 16L + 4L * (d + (long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch (got %ld, expected %ld)\n", nw, expected); return 3; }

    const float *template = (const float *)(hd + 4);
    const float *proj = template + d;
    const float *W = proj + (long)K * d;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            const float *prow = proj + (long)u * d;
            for (int j = 0; j < d; j++) {
                float xc = (float)xi[j] - template[j];
                sum += prow[j] * xc;
            }
            feat[u] = sum;
        }

        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int u = 0; u < K; u++) {
            float fu = feat[u];
            const float *Wrow = W + (long)u * C;
            for (int c = 0; c < C; c++) score[c] += fu * Wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feat); free(score);
    if (x) free(x);
    free(wb);
    return 0;
}
```