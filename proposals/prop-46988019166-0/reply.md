```hypothesis
We propose "label-rff": a linear model on Random Fourier Features approximating an RBF kernel. The 8x8 digit pixels are z-scored, then mapped via D random cosine features (bandwidth σ). A linear softmax classifier is trained on these features with Adam. This captures non-linear boundaries while inference costs only ~D×d FLOPs (D=64..128). On optdigits, RBF kernels excel; RFF should surpass label-linear (0.9613) and approach MLP accuracy with lower latency than kNN. Failure: dev accuracy ≤ 0.9613.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
D_CANDIDATES = [32, 64, 128]
SIGMA_CANDIDATES = [1.0, 2.0, 4.0, 8.0]

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 10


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

    # Deterministic split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_D = best_sigma = None
    best_W_lin = best_b_lin = None
    best_w_rff = best_b_rff = None
    best_enc_means = best_enc_stds = None

    for D in D_CANDIDATES:
        for sigma in SIGMA_CANDIDATES:
            # Candidate-specific seed for reproducibility
            cand_seed = SEED * 10000 + D * 100 + int(sigma * 10)
            cand_rng = np.random.default_rng(cand_seed)

            # Encoding on training part only
            enc_means = X_train.mean(axis=0).astype(np.float32)
            enc_stds = X_train.std(axis=0).astype(np.float32)
            enc_stds[enc_stds == 0] = 1.0

            def encode(X_raw):
                return ((X_raw.astype(np.float32) - enc_means) / enc_stds).astype(np.float32)

            Z_train = encode(X_train)
            Z_tune = encode(X_tune)

            # Random Fourier Features
            w_rff = cand_rng.normal(0, 1.0 / sigma, size=(D, d)).astype(np.float32)
            b_rff = cand_rng.uniform(0, 2 * math.pi, size=D).astype(np.float32)
            scale = math.sqrt(2.0 / D)

            def rff_transform(Z):
                return scale * np.cos(Z @ w_rff.T + b_rff)

            Phi_train = rff_transform(Z_train)
            Phi_tune = rff_transform(Z_tune)

            # Linear softmax on RFF
            W_lin = (cand_rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
            b_lin = np.zeros(C, np.float32)
            params = [W_lin, b_lin]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0
            n_tr = Phi_train.shape[0]
            epochs = min(TUNE_EPOCHS, math.ceil(SAMPLES / n_tr))
            for _ in range(epochs):
                order = cand_rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s + BATCH]
                    phi, yy = Phi_train[idx], y_train[idx]
                    S = phi @ W_lin + b_lin
                    S -= S.max(axis=1, keepdims=True)
                    P = np.exp(S)
                    P /= P.sum(axis=1, keepdims=True)
                    P[np.arange(len(yy)), yy] -= 1.0
                    g = (P / len(yy)).astype(np.float32)
                    grads = [phi.T @ g + L2 * W_lin, g.sum(0)]
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                        p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

            # Evaluate on tuning split
            S_tune = Phi_tune @ W_lin + b_lin
            pred = S_tune.argmax(axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_D = D
                best_sigma = sigma
                best_W_lin = W_lin.copy()
                best_b_lin = b_lin.copy()
                best_w_rff = w_rff.copy()
                best_b_rff = b_rff.copy()
                best_enc_means = enc_means.copy()
                best_enc_stds = enc_stds.copy()

    # Final training on all data with best hyperparameters
    cand_seed = SEED * 10000 + best_D * 100 + int(best_sigma * 10)
    cand_rng = np.random.default_rng(cand_seed)

    # Encoding on full training set
    enc_means = X.mean(axis=0).astype(np.float32)
    enc_stds = X.std(axis=0).astype(np.float32)
    enc_stds[enc_stds == 0] = 1.0
    Z_full = ((X.astype(np.float32) - enc_means) / enc_stds).astype(np.float32)

    # Regenerate RFF (deterministic)
    w_rff = cand_rng.normal(0, 1.0 / best_sigma, size=(best_D, d)).astype(np.float32)
    b_rff = cand_rng.uniform(0, 2 * math.pi, size=best_D).astype(np.float32)
    scale = math.sqrt(2.0 / best_D)
    Phi_full = scale * np.cos(Z_full @ w_rff.T + b_rff)

    # Retrain linear on full data
    W_lin = (cand_rng.uniform(-1, 1, (best_D, C)) * math.sqrt(6.0 / best_D)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_full = Phi_full.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for _ in range(epochs):
        order = cand_rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi_full[idx], y[idx]
            S = phi @ W_lin + b_lin
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [phi.T @ g + L2 * W_lin, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    # Format: magic(4), d, D, C (int32 each)
    #         enc_means[d], enc_stds[d] (float32)
    #         w_rff[D*d], b_rff[D] (float32)
    #         scale (float32)
    #         W_lin[D*C], b_lin[C] (float32)
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<4i", magic, d, best_D, C)
    out += enc_means.astype("<f4").tobytes()
    out += enc_stds.astype("<f4").tobytes()
    out += w_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += struct.pack("<f", scale)
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class 0..9. */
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    /* Expected file size:
       16 header
       + 2*d*4 (enc_means, enc_stds)
       + D*d*4 (w_rff)
       + D*4   (b_rff)
       + 4     (scale)
       + D*C*4 (W_lin)
       + C*4   (b_lin)
    */
    long expected = 16L
        + 2L * d * 4
        + (long)D * d * 4
        + (long)D * 4
        + 4
        + (long)D * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *enc_means = ptr; ptr += d;
    const float *enc_stds  = ptr; ptr += d;
    const float *w_rff     = ptr; ptr += (long)D * d;
    const float *b_rff     = ptr; ptr += D;
    const float scale      = *ptr++; 
    const float *W_lin     = ptr; ptr += (long)D * C;
    const float *b_lin     = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *phi = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Compute RFF features: phi = scale * cos( (x_enc) @ w_rff^T + b_rff ) */
        for (int u = 0; u < D; u++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float z = (xi[j] - enc_means[j]) / enc_stds[j];
                sum += z * w_rff[(long)u * d + j];
            }
            phi[u] = scale * cosf(sum + b_rff[u]);
        }

        /* Linear layer: scores = phi @ W_lin + b_lin */
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int u = 0; u < D; u++) {
            float p = phi[u];
            for (int c = 0; c < C; c++) scores[c] += p * W_lin[(long)u * C + c];
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(phi); free(scores);
    return 0;
}
```