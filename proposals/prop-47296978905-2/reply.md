```hypothesis
Family: label-fm (Factorization Machine with shared embeddings). 
Why: Adult has 14 mixed-type features; pairwise interactions capture non-linearities missed by linear models. 
Shared embeddings (K=8) keep parameters small (~140 KB) and inference fast (O(d*K) via sum trick). 
If dev accuracy ≤ label-linear (0.8524) or Ir/item > 1000, the family does not justify its complexity.
```
```python
"""Factorization Machine with shared embeddings for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x464D4C31, d, K, C; float32 w0[C], w[C][d][256], v[d][256][K]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters chosen on tuning split (last 20% of train.in)
SEED = 1
K = 8                # embedding dimension
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
TUNE_EPOCHS = 30
TUNE_FRACTION = 0.2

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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Split for tuning (last 20% in file order)
    split = int(n * (1 - TUNE_FRACTION))
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    def train_eval(X_tr, y_tr, X_va, y_va, epochs, lr, K, verbose=False):
        rng = np.random.default_rng(SEED)
        # Parameters
        w0 = np.zeros(C, np.float32)
        w = (rng.normal(0, 0.01, (C, d, 256)) * 0.01).astype(np.float32)
        v = (rng.normal(0, 0.01, (d, 256, K)) * 0.01).astype(np.float32)
        params = [w0, w, v]
        # Adam state
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        def forward(Xb):
            B = Xb.shape[0]
            # Linear term: w0 + sum_f w[:, f, Xb[:,f]]
            lin = w0 + np.sum(w[:, np.arange(d), Xb.T], axis=2).T  # (B, C)
            # Interaction term via sum trick
            # v_sum: (B, K), v_sq_sum: (B, K)
            v_sum = np.zeros((B, K), np.float32)
            v_sq_sum = np.zeros((B, K), np.float32)
            for f in range(d):
                vf = v[f, Xb[:, f]]          # (B, K)
                v_sum += vf
                v_sq_sum += vf * vf
            inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)  # (B,)
            logits = lin + inter[:, None]       # (B, C)
            return logits, v_sum, v_sq_sum

        def loss_grad(logits, yb):
            B = logits.shape[0]
            # Softmax
            maxl = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxl)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B
            return probs.astype(np.float32)   # dL/dlogits (B, C)

        for ep in range(epochs):
            order = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X_tr[idx], y_tr[idx]
                logits, v_sum, v_sq_sum = forward(Xb)
                grad_logits = loss_grad(logits, yb)   # (B, C)

                # Gradients
                gw0 = grad_logits.sum(axis=0)                     # (C,)
                gw = np.zeros_like(w)
                gv = np.zeros_like(v)

                # Linear weights gradient
                for f in range(d):
                    gw[:, f, Xb[:, f]] += grad_logits.T          # (C, B) += (C, B)

                # Interaction gradient: dL/dinter = sum_c grad_logits[:,c]  (B,)
                grad_inter = grad_logits.sum(axis=1)              # (B,)
                # d(inter)/dv_f = v_sum - v_f
                for f in range(d):
                    vf = v[f, Xb[:, f]]                           # (B, K)
                    gv[f, Xb[:, f]] += grad_inter[:, None] * (v_sum - vf)

                # L2 regularization
                gw += L2 * w
                gv += L2 * v

                grads = [gw0, gw, gv]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v_adam = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v_adam *= 0.999; v_adam += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v_adam / (1 - 0.999 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            if verbose and X_va is not None:
                logits_va, _, _ = forward(X_va)
                pred = logits_va.argmax(axis=1)
                acc = (pred == y_va).mean()
                print(f"  epoch {ep+1}: val acc {acc:.4f}")

        return params

    # Quick grid search on tuning split
    best_acc = -1
    best_K = K
    best_lr = LR
    for K_cand in [4, 8, 16]:
        for lr_cand in [0.01, 0.005]:
            params = train_eval(X_tr, y_tr, X_va, y_va, TUNE_EPOCHS, lr_cand, K_cand)
            logits_va, _, _ = forward_va = (lambda p: (lambda X: (p[0] + np.sum(p[1][:, np.arange(d), X.T], axis=2).T + 0.5 * np.sum((np.sum(p[2][np.arange(d), X.T], axis=1))**2 - np.sum(p[2][np.arange(d), X.T]**2, axis=1), axis=1)[:, None])(X_va))(params)
            pred = logits_va.argmax(axis=1)
            acc = (pred == y_va).mean()
            if acc > best_acc:
                best_acc, best_K, best_lr = acc, K_cand, lr_cand
    print(f"Tuning: best K={best_K}, lr={best_lr}, acc={best_acc:.4f}")

    # Retrain on full data with best hyperparameters
    rng = np.random.default_rng(SEED)
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d, 256)) * 0.01).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, 256, best_K)) * 0.01).astype(np.float32)
    params = [w0, w, v]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_full(Xb):
        B = Xb.shape[0]
        lin = w0 + np.sum(w[:, np.arange(d), Xb.T], axis=2).T
        v_sum = np.zeros((B, best_K), np.float32)
        v_sq_sum = np.zeros((B, best_K), np.float32)
        for f in range(d):
            vf = v[f, Xb[:, f]]
            v_sum += vf
            v_sq_sum += vf * vf
        inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
        return lin + inter[:, None], v_sum, v_sq_sum

    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, v_sum, v_sq_sum = forward_full(Xb)
            grad_logits = loss_grad(logits, yb)

            gw0 = grad_logits.sum(axis=0)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for f in range(d):
                gw[:, f, Xb[:, f]] += grad_logits.T
            grad_inter = grad_logits.sum(axis=1)
            for f in range(d):
                vf = v[f, Xb[:, f]]
                gv[f, Xb[:, f]] += grad_inter[:, None] * (v_sum - vf)

            gw += L2 * w
            gv += L2 * v
            grads = [gw0, gw, gv]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_adam = state[i]
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= best_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    w0, w, v = params
    # Write weights
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, best_K, C)
    out = header
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights: magic 0x464D4C31, int32 d, K, C; float32 w0[C], w[C][d][256], v[d][256][K].
 * Output: N records, each 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    size_t exp = 16 + 4L * C + 4L * C * d * 256 + 4L * d * 256 * K;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w  = w0 + C;
    const float *v  = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);
    float *v_sq_sum = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int f = 0; f < d; f++) {
            const float *wf = w + ((long)c * d + f) * 256; // base for this feature across classes
            for (int c = 0; c < C; c++) scores[c] += w[((long)c * d + f) * 256 + xi[f]];
        }

        // Interaction term via sum trick
        memset(v_sum, 0, sizeof(float) * K);
        memset(v_sq_sum, 0, sizeof(float) * K);
        for (int f = 0; f < d; f++) {
            const float *vf = v + ((long)f * 256 + xi[f]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vf[kk];
                v_sum[kk] += val;
                v_sq_sum[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = v_sum[kk];
            inter += 0.5f * (s * s - v_sq_sum[kk]);
        }
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```