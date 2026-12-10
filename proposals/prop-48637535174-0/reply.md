```hypothesis
label-rff: Random Fourier Features approximating an RBF kernel. The 8x8 digit pixels have smooth spatial correlations that an RBF kernel captures better than linear models. With 128 features and tuned bandwidth (gamma), it should exceed label-linear's 96.1% accuracy while staying under label-mlp16's 8686 Ir/item. Failure: dev accuracy < 96.1% or Ir/item > 8686.
```
```python
"""label-rff: Random Fourier Features (RBF kernel approx) + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
N_FEATURES = 128  # must be even; 128 features = 64 cos/sin pairs
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
GAMMA_CANDIDATES = [0.003, 0.01, 0.03, 0.1, 0.3]  # RBF bandwidth parameter


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def zscore_apply(X, mu, sd):
    return (X - mu) / sd


def rff_features(Z, W, b):
    # Z: (n, d), W: (m, d), b: (m,)
    # Returns (n, m) = sqrt(2/m) * cos(Z @ W.T + b)
    proj = Z @ W.T + b  # (n, m)
    np.cos(proj, out=proj)
    proj *= math.sqrt(2.0 / W.shape[0])
    return proj


def train_logistic(Z, y, C, rng, epochs, batch, lr, l2):
    n, m = Z.shape
    W = (rng.uniform(-1, 1, (m, C)) * math.sqrt(6.0 / m)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            grads = [z.T @ G + l2 * W, G.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    
    # Tuning split: last 20% in file order
    n_tune = n // 5
    X_train, X_tune = X[:-n_tune], X[-n_tune:]
    y_train, y_tune = y[:-n_tune], y[-n_tune:]
    
    # Z-score on training set only
    mu, sd = zscore_fit(X_train.astype(np.float64))
    Z_train = zscore_apply(X_train.astype(np.float64), mu, sd).astype(np.float32)
    Z_tune = zscore_apply(X_tune.astype(np.float64), mu, sd).astype(np.float32)
    
    rng = np.random.default_rng(SEED)
    # Base random projection (shared, scaled by sqrt(gamma))
    W_base = rng.normal(0, 1, (N_FEATURES, d)).astype(np.float32)
    b_base = rng.uniform(0, 2*math.pi, N_FEATURES).astype(np.float32)
    
    best_gamma, best_acc = GAMMA_CANDIDATES[0], -1.0
    for gamma in GAMMA_CANDIDATES:
        W = W_base * math.sqrt(gamma)
        b = b_base
        Phi_train = rff_features(Z_train, W, b)
        Phi_tune = rff_features(Z_tune, W, b)
        
        # Quick train (fewer epochs for tuning)
        W_out, b_out = train_logistic(Phi_train, y_train, C, np.random.default_rng(SEED), 
                                      min(20, MAX_EPOCHS), BATCH, LR, L2)
        
        # Evaluate
        S = Phi_tune @ W_out + b_out
        pred = S.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_gamma = acc, gamma
    
    # Retrain on full training set with best gamma
    Z_full = zscore_apply(X.astype(np.float64), mu, sd).astype(np.float32)
    W_best = W_base * math.sqrt(best_gamma)
    b_best = b_base
    Phi_full = rff_features(Z_full, W_best, b_best)
    W_out, b_out = train_logistic(Phi_full, y, C, np.random.default_rng(SEED),
                                  MAX_EPOCHS, BATCH, LR, L2)
    
    # Save weights
    # Magic: 0x52464631 ("RFF1"), d, N_FEATURES, C, best_gamma
    # Then: mu[d], sd[d], W_best[M][d], b_best[M], W_out[M][C], b_out[C]
    magic = 0x52464631
    out = struct.pack("<5if", magic, d, N_FEATURES, C, best_gamma)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_best.astype("<f4").tobytes()
    out += b_best.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff: Random Fourier Features + linear classifier.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x52464631), d, M, C, gamma; float32 mu[d], sd[d], W[M][d], b[M], Wout[M][C], bout[C] */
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
    if (hd[0] != 0x52464631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    float gamma = *(float *)(hd + 4);
    
    float *ptr = (float *)(hd + 5);  // after 5 int32 = 20 bytes
    float *mu = ptr; ptr += d;
    float *sd = ptr; ptr += d;
    float *W = ptr; ptr += (long)M * d;
    float *b = ptr; ptr += M;
    float *Wout = ptr; ptr += (long)M * C;
    float *bout = ptr; ptr += C;
    
    // Validate size
    long expected = 20 + 4L * (2L * d + (long)M * d + M + (long)M * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * M);
    float *score = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Compute RFF features: feat = sqrt(2/M) * cos( (xi - mu)/sd @ W.T + b )
        for (int m = 0; m < M; m++) {
            float sum = b[m];
            const float *Wm = W + (long)m * d;
            for (int j = 0; j < d; j++) {
                float z = (xi[j] - mu[j]) / sd[j];
                sum += z * Wm[j];
            }
            feat[m] = cosf(sum) * sqrtf(2.0f / M);
        }
        
        // Linear classification
        for (int c = 0; c < C; c++) score[c] = bout[c];
        for (int m = 0; m < M; m++) {
            float fm = feat[m];
            const float *Wm = Wout + (long)m * C;
            for (int c = 0; c < C; c++) score[c] += fm * Wm[c];
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```