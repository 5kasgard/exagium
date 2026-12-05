```hypothesis
Family: label-fm (Factorization Machine with class-specific factors). 
Why: Adult has mixed ordinal/categorical features; FM captures pairwise interactions via low-rank factors, boosting accuracy over linear models while keeping inference O(d*K) per class. 
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1000 Ir/item.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Learns per-class linear weights and factor matrices (K factors).
Trains with Adam on cross-entropy, tunes K/lr/epochs/L2 on last 20% of train.in,
then retrains on full train. Exports weights as:
  magic(0x464D4C31), d, C, K (int32)
  W[C][d][256] (float32), V[C][d][256][K] (float32), b[C] (float32)
"""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    'K': [4, 8],
    'lr': [0.01, 0.003],
    'epochs': [10, 20],
    'L2': [1e-4, 1e-3],
    'batch': [64, 256]
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_loss_grad(scores, y):
    """scores: (n, C), y: (n,) int. Returns loss, grad_scores (n, C)."""
    n, C = scores.shape
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def compute_scores(X, W, V, b):
    """X: (n, d) uint8. Returns scores (n, C)."""
    n, d = X.shape
    C, _, K = V.shape[0], V.shape[1], V.shape[2]
    scores = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        # linear term
        lin = b[c] + np.sum(W[c, np.arange(d), X], axis=1)
        # interaction term
        inter = np.zeros(n, dtype=np.float32)
        for f in range(K):
            Vf = V[c, np.arange(d), X, f]   # (n, d)
            sum_f = Vf.sum(axis=1)
            sum_sq = (Vf * Vf).sum(axis=1)
            inter += 0.5 * (sum_f * sum_f - sum_sq)
        scores[:, c] = lin + inter
    return scores

def train_fm(X, y, C, d, K, lr, epochs, L2, batch, rng, verbose=False):
    n = X.shape[0]
    # init
    W = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]
            yb = y[idx]
            # forward
            scores = compute_scores(xb, W, V, b)
            loss, g = softmax_loss_grad(scores, yb)  # g: (batch, C)
            # gradients
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)
            gb = np.zeros_like(b)
            for c in range(C):
                gc = g[:, c]  # (batch,)
                # linear grad
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(gW[c, j], vals, gc)
                gb[c] = gc.sum()
                # interaction grad
                for f in range(K):
                    Vf = V[c, np.arange(d), xb.T, f]  # (d, batch)
                    sum_f = Vf.sum(axis=0)  # (batch,)
                    # dL/dV = (sum_f - V) * gc
                    for j in range(d):
                        vals = xb[:, j]
                        vj = Vf[j]  # (batch,)
                        grad_v = (sum_f - vj) * gc
                        np.add.at(gV[c, j, :, f], vals, grad_v)
            # L2 regularization
            gW += L2 * W
            gV += L2 * V
            # Adam update
            t += 1
            for param, grad, m, v in [(W, gW, mW, vW), (V, gV, mV, vV), (b, gb, mb, vb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if verbose:
            print(f"epoch {ep+1}/{epochs}, loss {loss:.4f}")
    return W, V, b

def eval_acc(X, y, W, V, b):
    scores = compute_scores(X, W, V, b)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_weights = -1, None, None
    for K in GRID['K']:
        for lr in GRID['lr']:
            for epochs in GRID['epochs']:
                for L2 in GRID['L2']:
                    for batch in GRID['batch']:
                        W, V, b = train_fm(X_tr, y_tr, C, d, K, lr, epochs, L2, batch, rng)
                        acc = eval_acc(X_val, y_val, W, V, b)
                        if acc > best_acc:
                            best_acc = acc
                            best_params = (K, lr, epochs, L2, batch)
                            best_weights = (W.copy(), V.copy(), b.copy())
    print(f"Best tuning acc: {best_acc:.4f} with {best_params}", file=sys.stderr)
    # retrain on full train
    K, lr, epochs, L2, batch = best_params
    rng = np.random.default_rng(SEED)
    W, V, b = train_fm(X, y, C, d, K, lr, epochs, L2, batch, rng, verbose=True)
    # pack weights
    magic = 0x464D4C31  # "FML1"
    hdr = struct.pack("<4i", magic, d, C, K)
    out = hdr
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x464D4C31), d, C, K (int32),
 *   W[C][d][256] (float32), V[C][d][256][K] (float32), b[C] (float32)
 * Each input record is d bytes; output one byte class index (argmax).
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) {
        fprintf(stderr, "bad dimensions\n"); return 3;
    }
    long expected = 16
        + 4L * C * d * 256            // W
        + 4L * C * d * 256 * K        // V
        + 4L * C;                     // b
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)C * d * 256;
    const float *b = V + (long)C * d * 256 * K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // compute scores per class
        for (int c = 0; c < C; c++) {
            float s = b[c];
            // linear term
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                s += W[((long)c * d + j) * 256 + v];
            }
            // interaction term
            for (int f = 0; f < K; f++) {
                float sum_f = 0.0f, sum_sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    int v = xi[j];
                    float val = V[(((long)c * d + j) * 256 + v) * K + f];
                    sum_f += val;
                    sum_sq += val * val;
                }
                s += 0.5f * (sum_f * sum_f - sum_sq);
            }
            scores[c] = s;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```