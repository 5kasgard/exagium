```hypothesis
Family: label-lda (Linear Discriminant Analysis + logistic regression).
Why: LDA finds the 9 most discriminative linear projections for the 10 digit classes; a tiny logistic regression on this 9-D subspace captures nonlinear class boundaries better than a full 64-D linear model, while inference costs only ~666 FMA (64×9 project + 9×10 classify) — comparable to label-linear's 640 adds.
Failure: If within-class covariance is ill-conditioned or classes are non-Gaussian, LDA projections may not improve separation; dev accuracy ≤ 0.9613 would show it does not beat label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    Xf = X.astype(np.float64)

    # Class means and counts
    mu_c = np.zeros((C, d), np.float64)
    n_c = np.zeros(C, np.int64)
    for c in range(C):
        mask = (y == c)
        n_c[c] = mask.sum()
        mu_c[c] = Xf[mask].mean(axis=0)
    mu = Xf.mean(axis=0)

    # Within-class scatter
    Sw = np.zeros((d, d), np.float64)
    for c in range(C):
        Xc = Xf[y == c] - mu_c[c]
        Sw += Xc.T @ Xc

    # Between-class scatter
    Sb = np.zeros((d, d), np.float64)
    for c in range(C):
        diff = (mu_c[c] - mu).reshape(-1, 1)
        Sb += n_c[c] * (diff @ diff.T)

    # Generalized eigen: Sb w = λ Sw w  →  take top C-1 eigenvectors
    Sw_reg = Sw + 1e-6 * np.eye(d)
    L = np.linalg.cholesky(Sw_reg)
    Linv = np.linalg.inv(L)
    M = Linv @ Sb @ Linv.T
    eigvals, eigvecs = np.linalg.eigh(M)
    idx = np.argsort(eigvals)[::-1]
    W_lda = (Linv.T @ eigvecs)[:, idx]
    k = C - 1
    W = W_lda[:, :k].astype(np.float32)          # d x k
    offset = (mu @ W).astype(np.float32)         # k

    # Project and normalize
    Z_raw = (Xf @ W - offset).astype(np.float32) # n x k
    mu_z = Z_raw.mean(axis=0).astype(np.float32)
    std_z = Z_raw.std(axis=0).astype(np.float32)
    std_z[std_z == 0] = 1.0
    Z = (Z_raw - mu_z) / std_z

    # Linear logistic regression on Z (k features, C classes)
    rng = np.random.default_rng(SEED)
    W2 = np.zeros((k, C), np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
    epochs = min(MAX_EPOCHS, int(np.ceil(SAMPLES / n)))

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            z_batch = Z[idx_batch]
            y_batch = y[idx_batch]
            logits = z_batch @ W2 + b2
            g = softmax_grad(logits, y_batch)
            grad_W2 = z_batch.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grads = [grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, k, C, W[d*k], offset[k], mu_z[k], std_z[k], W2[k*C], b2[C]
    out = struct.pack("<4i", 0x4C444131, d, k, C)
    out += W.astype("<f4").tobytes()
    out += offset.astype("<f4").tobytes()
    out += mu_z.astype("<f4").tobytes()
    out += std_z.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k != C - 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * k + k + k + k + (long)k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *offset = W + (long)d * k;
    const float *mu_z = offset + k;
    const float *std_z = mu_z + k;
    const float *W2 = std_z + k;
    const float *b2 = W2 + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z_raw = malloc(sizeof(float) * k);
    float *z = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int j = 0; j < k; j++) z_raw[j] = -offset[j];
        for (int j = 0; j < d; j++) {
            const float *w_col = W + (long)j * k;
            float xj = (float)xi[j];
            for (int jj = 0; jj < k; jj++) z_raw[jj] += xj * w_col[jj];
        }
        for (int j = 0; j < k; j++) z[j] = (z_raw[j] - mu_z[j]) / std_z[j];

        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int j = 0; j < k; j++) {
            float zj = z[j];
            const float *w2_col = W2 + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * w2_col[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```