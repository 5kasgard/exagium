```hypothesis
Family: label-rff (Random Fourier Features + linear classifier). 
Why: Optdigits is a classic benchmark where RBF-kernel SVMs excel. Random Fourier Features approximate the RBF kernel with an explicit finite-dimensional mapping, allowing a fast linear model on top. This should surpass the linear baseline (0.9613) and approach the MLP scores (0.977) with a different inductive bias. 
Failure signal: If dev accuracy stays ≤ 0.962, the random features are not capturing the necessary non-linearity or the hyperparameter search is inadequate.
```
```python
"""label-rff: Random Fourier Features for optdigits.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic = 0x5246464C ('RFFL')
  int32 d, D, C
  float32 mean[d], std[d]
  float32 W_rff[D][d], b_rff[D]
  float32 W_cls[C][D], b_cls[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train)
GRID = {
    'D': [128, 256],
    'gamma': [0.1, 1.0, 10.0],
    'lr': [0.01, 0.1],
    'l2': [1e-4, 1e-3],
}
EPOCHS = 50
BATCH = 64
SAMPLES_PER_EPOCH = 600000  # not used directly, we use EPOCHS

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_rff(d, D, gamma, rng):
    # W ~ N(0, gamma^2), b ~ U(0, 2pi)
    W = (rng.normal(0, gamma, (D, d))).astype(np.float32)
    b = (rng.uniform(0, 2*math.pi, D)).astype(np.float32)
    return W, b

def rff_transform(X, W, b):
    # X: (n, d), W: (D, d), b: (D,) -> (n, D) cos(WX + b)
    return np.cos(X @ W.T + b, dtype=np.float32)

def train_logreg(X, y, C, lr, l2, epochs, batch, rng):
    n, D = X.shape
    W = np.zeros((C, D), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            Z, yy = X[idx], y[idx]
            # forward
            S = Z @ W.T + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            # gradients
            gW = G.T @ Z + l2 * W
            gb = G.sum(0)
            t += 1
            # Adam update
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def accuracy(X, y, W, b):
    S = X @ W.T + b
    pred = S.argmax(1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    n = X_all.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_va = X_all[:split], X_all[split:]
    y_tr, y_va = y_all[:split], y_all[split:]

    # normalize using train mean/std
    mu = X_tr.mean(0).astype(np.float32)
    sd = X_tr.std(0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_W_rff = best_b_rff = best_W_cls = best_b_cls = None

    for D in GRID['D']:
        for gamma in GRID['gamma']:
            W_rff, b_rff = make_rff(d, D, gamma, rng)
            Z_tr = rff_transform(X_tr_n, W_rff, b_rff)
            Z_va = rff_transform(X_va_n, W_rff, b_rff)
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    rng_train = np.random.default_rng(SEED)  # reset for each config
                    W_cls, b_cls = train_logreg(Z_tr, y_tr, C, lr, l2, EPOCHS, BATCH, rng_train)
                    acc = accuracy(Z_va, y_va, W_cls, b_cls)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (D, gamma, lr, l2)
                        best_W_rff, best_b_rff = W_rff, b_rff
                        best_W_cls, best_b_cls = W_cls, b_cls
                    print(f"D={D} gamma={gamma} lr={lr} l2={l2} -> val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best: D={best_params[0]} gamma={best_params[1]} lr={best_params[2]} l2={best_params[3]} acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters
    X_all_n = (X_all - mu) / sd
    D, gamma, lr, l2 = best_params
    # Re-generate same RFF weights (deterministic)
    W_rff, b_rff = make_rff(d, D, gamma, np.random.default_rng(SEED))
    Z_all = rff_transform(X_all_n, W_rff, b_rff)
    W_cls, b_cls = train_logreg(Z_all, y_all, C, lr, l2, EPOCHS, BATCH, np.random.default_rng(SEED))

    # Write weights.bin
    magic = 0x5246464C
    header = struct.pack("<4i", magic, d, D, C)
    out = header
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_cls.astype("<f4").tobytes()
    out += b_cls.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x5246464C, d, D, C
 *   float32 mean[d], std[d]
 *   float32 W_rff[D][d], b_rff[D]
 *   float32 W_cls[C][D], b_cls[C]
 */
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
    if (nw < 16 || hd[0] != 0x5246464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected size: 16 + 4*(d + d + D*d + D + C*D + C)
    long expected = 16 + 4L * (2L*d + (long)D*d + D + (long)C*D + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_rff = ptr; ptr += (long)D * d;
    const float *b_rff = ptr; ptr += D;
    const float *W_cls = ptr; ptr += (long)C * D;
    const float *b_cls = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *rff   = malloc(sizeof(float) * D);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        // RFF: cos(W_rff * xnorm + b_rff)
        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *Wrow = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) sum += Wrow[j] * xnorm[j];
            rff[u] = cosf(sum);
        }
        // linear classifier
        for (int c = 0; c < C; c++) {
            float sum = b_cls[c];
            const float *Wcrow = W_cls + (long)c * D;
            for (int u = 0; u < D; u++) sum += Wcrow[u] * rff[u];
            score[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```