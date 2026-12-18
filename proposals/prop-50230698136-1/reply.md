```hypothesis
Family: label-rff (Random Fourier Features approximating RBF kernel with linear readout).
Why: Optdigits is a classic benchmark where RBF SVMs reach ~99%; RFF gives explicit finite-dimensional features (cosine of random projections) enabling fast deterministic inference via one matrix multiply, cos, and linear layer. Baking per-pixel z-scoring into the projection weights avoids runtime encoding. Fixed seed ensures reproducible random weights.
Failure signal: dev accuracy < 0.975 or Ir/item > 50000 (slower than GBDT without accuracy gain).
```
```python
"""label-rff: Random Fourier Features for RBF kernel approximation + linear classifier.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Encodes ordinal pixels by z-score.
Generates D random Fourier features: phi(x) = sqrt(2/D) cos(W x_enc + b), W~N(0,gamma), b~U(0,2pi).
Trains linear model on phi with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Tunes D in {256,512,1024} and gamma in {0.1,0.5,1.0,2.0} on last 20% of train (file order), then retrains on all.
Exports: magic 0x52464631, d, D, C; float32 W_eff[D][d], b_eff[D], W_out[D][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D_CANDIDATES = (256, 512, 1024)
GAMMA_CANDIDATES = (0.1, 0.5, 1.0, 2.0)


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

    # Per-pixel z-score parameters (ordinal only per card)
    mu = X_bytes.mean(axis=0).astype(np.float64)
    sigma = X_bytes.std(axis=0).astype(np.float64)
    sigma[sigma == 0] = 1.0
    X_enc = (X_bytes.astype(np.float64) - mu) / sigma  # (n, d)

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_tr, X_va = X_enc[:split], X_enc[split:]
    y_tr, y_va = y[:split], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    def train_linear(Phi, yy, epochs):
        """Phi: (n, D), returns W_out (D, C), b_out (C)"""
        n, D = Phi.shape
        W = np.zeros((D, C), np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                z, yy_b = Phi[idx], yy[idx]
                S = z @ W + b
                S -= S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy_b)), yy_b] -= 1.0
                g = (P / len(yy_b)).astype(np.float32)
                grads = [z.T @ g + L2 * W, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        return W, b

    best_acc, best_D, best_gamma, best_W_out, best_b_out = -1, None, None, None, None

    for D in D_CANDIDATES:
        for gamma in GAMMA_CANDIDATES:
            # Generate projection weights (deterministic per D,gamma via sub-seed)
            sub_seed = hash((D, gamma)) & 0xFFFFFFFF
            rng_proj = np.random.default_rng(sub_seed)
            W_proj = (rng_proj.normal(0, math.sqrt(gamma), (D, d))).astype(np.float32)
            b_proj = (rng_proj.uniform(0, 2 * math.pi, D)).astype(np.float32)

            # Bake encoding into projection: W_eff = W_proj / sigma, b_eff = b_proj - sum_j W_proj[:,j] * mu[j] / sigma[j]
            W_eff = W_proj / sigma.astype(np.float32)  # (D, d)
            b_eff = b_proj - (W_proj @ (mu / sigma).astype(np.float32))  # (D,)

            # Compute RFF features for train and valid
            scale = math.sqrt(2.0 / D)
            Phi_tr = np.cos(X_tr @ W_eff.T + b_eff).astype(np.float32) * scale
            Phi_va = np.cos(X_va @ W_eff.T + b_eff).astype(np.float32) * scale

            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
            W_out, b_out = train_linear(Phi_tr, y_tr, epochs)

            # Validate
            S = Phi_va @ W_out + b_out
            pred = S.argmax(axis=1)
            acc = (pred == y_va).mean()
            if acc > best_acc:
                best_acc = acc
                best_D, best_gamma = D, gamma
                best_W_out, best_b_out = W_out.copy(), b_out.copy()
                best_W_eff, best_b_eff = W_eff.copy(), b_eff.copy()

    # Retrain on all data with best hyperparameters
    D, gamma = best_D, best_gamma
    sub_seed = hash((D, gamma)) & 0xFFFFFFFF
    rng_proj = np.random.default_rng(sub_seed)
    W_proj = (rng_proj.normal(0, math.sqrt(gamma), (D, d))).astype(np.float32)
    b_proj = (rng_proj.uniform(0, 2 * math.pi, D)).astype(np.float32)
    W_eff = W_proj / sigma.astype(np.float32)
    b_eff = b_proj - (W_proj @ (mu / sigma).astype(np.float32))

    scale = math.sqrt(2.0 / D)
    Phi_all = np.cos(X_enc @ W_eff.T + b_eff).astype(np.float32) * scale
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_out, b_out = train_linear(Phi_all, y, epochs)

    # Scale output weights by sqrt(2/D) so inference can skip phi scaling
    W_out *= scale

    # Write weights.bin
    magic = 0x52464631  # 'RFF1'
    hdr = struct.pack("<4i", magic, d, D, C)
    out = hdr
    out += best_W_eff.astype("<f4").tobytes()
    out += best_b_eff.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Weights: magic 0x52464631, int32 d, D, C; float32 W_eff[D][d], b_eff[D], W_out[D][C], b_out[C].
 * Input record: d bytes (pixels 0..16). Output record: 1 byte class (argmax, first max wins). */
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
    if (d != 64 || D < 1 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_eff = (const float *)(hd + 4);
    const float *b_eff = W_eff + (long)D * d;
    const float *W_out = b_eff + D;
    const float *b_out = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * D);
    float *score = (float *)malloc(sizeof(float) * C);
    if (!acc || !score) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int w = 0; w < D; w++) acc[w] = b_eff[w];
        for (int j = 0; j < d; j++) {
            float xv = (float)xi[j];
            const float *wcol = W_eff + (long)j * D;  // W_eff is [D][d] row-major, so column j has stride D
            for (int w = 0; w < D; w++) acc[w] += xv * wcol[w];
        }
        for (int w = 0; w < D; w++) acc[w] = cosf(acc[w]);

        for (int c = 0; c < C; c++) score[c] = b_out[c];
        for (int w = 0; w < D; w++) {
            float phi = acc[w];
            const float *wrow = W_out + (long)w * C;
            for (int c = 0; c < C; c++) score[c] += phi * wrow[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```