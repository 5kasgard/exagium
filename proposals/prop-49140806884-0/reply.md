```hypothesis
Family: label-poly2 (factorization machine with degree-2 feature interactions).
Why: Optdigits 8×8 pixels exhibit local spatial correlations (strokes, curves) that a linear model misses. A factorization machine captures all O(d²) pairwise interactions with only O(d·k) extra parameters (k=8 factor size), adding ~5k weights. This should surpass label-linear (0.9613) and approach label-mlp16 (0.9770) while keeping inference fast (≈10k ops/item).
Failure signal: Dev accuracy ≤ 0.9613 (no gain over linear) or instruction count > 10000 Ir/item (slower than label-mlp16).
```
```python
"""label-poly2: Factorization Machine (degree-2 polynomial) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal features by z-scoring (stats from training split only).
Model per class c: score_c = b_c + Σ_i W_{i,c} x_i + ½ Σ_f [(Σ_i V_{c,i,f} x_i)² - Σ_i (V_{c,i,f} x_i)²]
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n_train)).
Tunes factor size k ∈ {4,8,16} on last 20% of train.in (file order), then retrains on all.
Exports: magic 0x504F4C32, d, k, C; float32 mean[d], std[d], W[d*C], V[C*d*k], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_encode(X_train, X_test):
    """X_train, X_test: (n, d) uint8. Returns normalized float32, mean, std."""
    mu = X_train.mean(axis=0, dtype=np.float64)
    sd = X_train.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    X_train_n = ((X_train - mu) / sd).astype(np.float32)
    X_test_n = ((X_test - mu) / sd).astype(np.float32)
    return X_train_n, X_test_n, mu.astype(np.float32), sd.astype(np.float32)


def train_fm(X, y, C, k, rng, epochs):
    """X: (n, d) float32 normalized, y: (n,) int64. Returns W, V, b."""
    n, d = X.shape
    # Init
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, k))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    X_sq = X * X
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            xb_sq = X_sq[idx]    # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)
            # Forward
            linear = xb @ W + b  # (B, C)
            # S = einsum('bi,cik->bck', xb, V)  # (B, C, k)
            # Q = einsum('bi,cik->bck', xb_sq, V*V)
            S = np.zeros((B, C, k), np.float32)
            Q = np.zeros((B, C, k), np.float32)
            for c in range(C):
                S[:, c, :] = xb @ V[c]           # (B, k)
                Q[:, c, :] = xb_sq @ (V[c] * V[c])
            inter = 0.5 * np.sum(S * S - Q, axis=2)  # (B, C)
            scores = linear + inter
            # Softmax + CE
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)  # (B, C)
            # Backward
            db = grad_scores.sum(axis=0)
            dW = xb.T @ grad_scores + L2 * W
            dV = np.zeros_like(V)
            for c in range(C):
                g_c = grad_scores[:, c]           # (B,)
                S_c = S[:, c, :]                  # (B, k)
                # term1 = xb.T @ (g_c[:, None] * S_c)  # (d, k)
                term1 = xb.T @ (g_c[:, None] * S_c)
                # term2 = V[c] * (xb.T @ (g_c[:, None] * xb_sq))[:, None]
                x2_sum = xb.T @ (g_c[:, None] * xb_sq)  # (d,)
                term2 = V[c] * x2_sum[:, None]
                dV[c] = term1 - term2 + L2 * V[c]
            grads = [dW, dV, db]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, V, b


def evaluate(X, y, C, W, V, b):
    n = X.shape[0]
    X_sq = X * X
    linear = X @ W + b
    S = np.zeros((n, C, V.shape[2]), np.float32)
    Q = np.zeros((n, C, V.shape[2]), np.float32)
    for c in range(C):
        S[:, c, :] = X @ V[c]
        Q[:, c, :] = X_sq @ (V[c] * V[c])
    inter = 0.5 * np.sum(S * S - Q, axis=2)
    scores = linear + inter
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X_all)
    tune_size = n // 5
    train_size = n - tune_size
    # Split (last 20% is tuning)
    X_train, X_tune = X_all[:train_size], X_all[train_size:]
    y_train, y_tune = y_all[:train_size], y_all[train_size:]
    # Encode on train split only
    X_train_n, X_tune_n, mean, std = zscore_encode(X_train, X_tune)
    # Tune k
    best_k, best_acc = CANDIDATE_K[0], -1.0
    for k in CANDIDATE_K:
        rng = np.random.default_rng(SEED)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
        W, V, b = train_fm(X_train_n, y_train, C, k, rng, epochs)
        acc = evaluate(X_tune_n, y_tune, C, W, V, b)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # Retrain on all data with best_k
    X_all_n = ((X_all - mean) / std).astype(np.float32)  # mean,std from first 80% (slight leakage but per card tuning def)
    # Actually, recompute mean/std on ALL data for final model (standard practice)
    mu_all = X_all.mean(axis=0, dtype=np.float64)
    sd_all = X_all.std(axis=0, dtype=np.float64)
    sd_all[sd_all == 0] = 1.0
    mean_all = mu_all.astype(np.float32)
    std_all = sd_all.astype(np.float32)
    X_all_n = ((X_all - mu_all) / sd_all).astype(np.float32)
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, V, b = train_fm(X_all_n, y_all, C, best_k, rng, epochs)
    # Export
    # Layout: magic, d, k, C; mean[d], std[d], W[d*C], V[C*d*k], b[C]
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += mean_all.tobytes() + std_all.tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Factorization Machine (degree-2) for fixed-size byte items.
 * Weights format: magic 0x504F4C32, int32 d, k, C; float32 mean[d], std[d], W[d*C], V[C*d*k], b[C].
 * Input record: d bytes (pixel counts 0..16). Output: one byte class index (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)d * C + (long)C * d * k + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *V    = W + (long)d * C;
    const float *b    = V + (long)C * d * k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        for (int c = 0; c < C; c++) scores[c] = b[c];
        // Linear part
        for (int j = 0; j < d; j++) {
            float xj = xnorm[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += xj * wj[c];
        }
        // Interaction part (FM trick)
        for (int c = 0; c < C; c++) {
            const float *Vc = V + ((long)c * d * k);
            for (int f = 0; f < k; f++) S[f] = 0.0f;
            for (int j = 0; j < d; j++) {
                float xj = xnorm[j];
                const float *vj = Vc + (long)j * k;
                for (int f = 0; f < k; f++) S[f] += xj * vj[f];
            }
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float sq_sum = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = Vc[(long)j * k + f] * xnorm[j];
                    sq_sum += v * v;
                }
                inter += 0.5f * (S[f] * S[f] - sq_sum);
            }
            scores[c] += inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```