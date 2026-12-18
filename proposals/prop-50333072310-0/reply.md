```hypothesis
Label-RFF: Random Fourier Features approximating an RBF kernel, followed by logistic regression.
The 8x8 digit pixels (0..16) have smooth non-linear decision boundaries; RFF captures this with a fixed
feature map enabling fast inference (dense matmul + cos + linear). Fixed seed for W,b; gamma/D chosen on
tuning split (last 20% of train). If dev accuracy < 0.975 the kernel approximation is insufficient here.
```

```python
"""Label-RFF: Random Fourier Features + logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# RFF hyperparameters (will be tuned on validation split)
GAMMA_CANDIDATES = [0.01, 0.1, 1.0]
D_CANDIDATES = [256, 512, 1024]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # All features are ordinal per card
    X = X_bytes.astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X_norm = (X - mu) / sd

    # Tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X_norm[:split], X_norm[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    def train_rff(D, gamma, X_tr, y_tr, X_val, y_val):
        # Generate random weights W ~ N(0, gamma*I), b ~ Uniform(0, 2π)
        W_rff = rng.normal(0.0, math.sqrt(gamma), size=(D, d)).astype(np.float32)
        b_rff = rng.uniform(0.0, 2 * math.pi, size=D).astype(np.float32)

        def featurize(X):
            # phi = sqrt(2/D) * cos(X @ W.T + b)
            Z = X @ W_rff.T + b_rff
            np.cos(Z, out=Z)
            Z *= math.sqrt(2.0 / D)
            return Z.astype(np.float32)

        Z_tr = featurize(X_tr)
        Z_val = featurize(X_val)
        k = Z_tr.shape[1]

        # Logistic regression on features
        W = np.zeros((k, C), np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        def sg(S, yy):
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            return (P / len(yy)).astype(np.float32)

        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))):
            order = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_tr[idx], y_tr[idx]
                g = sg(z @ W + b, yy)
                grads = [z.T @ g + L2 * W, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # Validation accuracy
        scores = Z_val @ W + b
        preds = scores.argmax(axis=1)
        acc = (preds == y_val).mean()
        return acc, W_rff, b_rff, W, b

    # Grid search on tuning split
    best_acc = -1.0
    best_cfg = None
    best_params = None
    for D in D_CANDIDATES:
        for gamma in GAMMA_CANDIDATES:
            acc, W_rff, b_rff, W, b = train_rff(D, gamma, X_tr, y_tr, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (D, gamma)
                best_params = (W_rff, b_rff, W, b)

    D, gamma = best_cfg
    W_rff, b_rff, W, b = best_params

    # Retrain on full training set with best config
    Z_full = np.cos(X_norm @ W_rff.T + b_rff) * math.sqrt(2.0 / D)
    Z_full = Z_full.astype(np.float32)

    W = np.zeros((D, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: magic, d, D, C, gamma, W_rff[D][d], b_rff[D], mean[d], sd[d], W[C][D], b[C]
    # All float32 little-endian
    magic = 0x52464631  # 'RFF1'
    hdr = struct.pack("<5i1f", magic, d, D, C, 0, gamma)  # 5th int reserved
    # Use mean, sd as float32
    mean_f32 = mu.astype("<f4")
    sd_f32 = sd.astype("<f4")
    out = (hdr +
           W_rff.astype("<f4").tobytes() +
           b_rff.astype("<f4").tobytes() +
           mean_f32.tobytes() +
           sd_f32.tobytes() +
           W.astype("<f4").tobytes() +
           b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Label-RFF inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: int32 magic(0x52464631), d, D, C, reserved; float32 gamma;
 *   float32 W_rff[D][d], b_rff[D], mean[d], sd[d], W_out[C][D], b_out[C]. */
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
    int32_t *hdi = (int32_t *)wb;
    if (nw < 24 || hdi[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdi[1], D = hdi[2], C = hdi[3];
    float gamma = *(float *)(hdi + 5);
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *ptr = (const float *)(hdi + 6);  // after 6 int32s = 24 bytes
    const float *W_rff = ptr; ptr += (long)D * d;
    const float *b_rff = ptr; ptr += D;
    const float *mean = ptr; ptr += d;
    const float *sd = ptr; ptr += d;
    const float *W_out = ptr; ptr += (long)C * D;
    const float *b_out = ptr;

    // Validate total size
    long expected = 24 + 4 + (long)D * d * 4 + D * 4 + d * 4 + d * 4 + (long)C * D * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    float *xin = malloc(sizeof(float) * d);

    const float scale = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input
        for (int j = 0; j < d; j++) {
            xin[j] = (xi[j] - mean[j]) / sd[j];
        }

        // RFF: z = scale * cos(xin @ W_rff.T + b_rff)
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *wrow = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) {
                sum += xin[j] * wrow[j];
            }
            z[u] = scale * cosf(sum);
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            const float *wrow = W_out + (long)c * D;
            for (int u = 0; u < D; u++) {
                sum += z[u] * wrow[u];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```