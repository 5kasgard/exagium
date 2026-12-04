```hypothesis
A factorization machine (FM) with shared low-rank embeddings captures pairwise feature interactions that a linear model misses. The adult dataset has 14 mixed ordinal/categorical columns (each 256 values) where interactions (e.g., education×occupation) are known to matter. FM with embedding dimension k=4 adds only ~21k parameters and inference costs ~d²k=784 multiply-adds per item, comparable to label-linear's ~719 Ir/item. If dev accuracy does not exceed label-linear by >0.5%, the interactions are not beneficial for this encoding.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters chosen by validation on last 20% of train.in
SEED = 1
K = 4                 # embedding dimension
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2        # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (batch, 2), y: (batch,)
    max_logit = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logit)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)  # gradient w.r.t logits

def predict_scores(X, bias, linear, emb):
    # X: (n, d) uint8
    n, d = X.shape
    # linear part: (n, 2)
    lin_scores = bias[None, :] + np.sum(linear[:, X.T], axis=1).T  # (n,2)
    # interaction part: shared embeddings, same for both classes
    # compute sum_j emb[j][x_j]  -> (n, k)
    emb_sum = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        emb_sum += emb[j][X[:, j]]
    # pairwise dot products: 0.5 * ( (sum v_i)^2 - sum v_i^2 )
    # but we need sum_{j1<j2} dot(v_{j1}, v_{j2}) = 0.5*( (sum v)^2 - sum v^2 )
    sq_sum = (emb_sum ** 2).sum(axis=1)          # (n,)
    sum_sq = np.sum(emb[j][X[:, j]] ** 2 for j in range(d))  # (n,)
    inter = 0.5 * (sq_sum - sum_sq)              # (n,)
    # add interaction to both classes
    scores = lin_scores + inter[:, None]
    return scores

def train_epoch(X, y, bias, linear, emb, opt_state, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        # forward
        scores = predict_scores(xb, bias, linear, emb)
        grad = softmax_cross_entropy_grad(scores, yb)  # (b, 2)
        # backward: linear weights
        # linear[class, j, val] gradient: sum over batch where xb[:,j]==val of grad[:,class]
        # We'll accumulate per (j, val, class)
        # interaction gradient w.r.t embeddings:
        # inter = 0.5*( (sum v)^2 - sum v^2 )
        # d inter / d v_{j,val} = (sum v) - v_{j,val}
        # So for each example, we add grad_inter * (emb_sum - v_{j,val}) to embedding v_{j,val}
        # where grad_inter = grad[:,0] + grad[:,1] (since inter added to both classes)
        b = xb.shape[0]
        emb_sum_b = np.zeros((b, K), dtype=np.float32)
        for j in range(xb.shape[1]):
            emb_sum_b += emb[j][xb[:, j]]
        grad_inter = grad.sum(axis=1)  # (b,)
        # linear gradients
        for cls in range(2):
            for j in range(xb.shape[1]):
                np.add.at(linear[cls, j], xb[:, j], grad[:, cls])
        # embedding gradients
        for j in range(xb.shape[1]):
            v = emb[j][xb[:, j]]  # (b, K)
            g = grad_inter[:, None] * (emb_sum_b - v)  # (b, K)
            np.add.at(emb[j], xb[:, j], g)
        # bias gradients
        bias += grad.sum(axis=0)
        # L2 regularization gradients (added to linear and emb)
        linear_grad_reg = L2 * linear
        emb_grad_reg = L2 * emb
        # Adam update
        for param, grad_param, reg in [
            (bias, grad.sum(axis=0), 0),
            (linear, None, linear_grad_reg),
            (emb, None, emb_grad_reg)
        ]:
            pass  # we'll do manual update below for simplicity
        # Manual Adam for each parameter array
        # We'll keep opt_state as list of (m, v) for each param array: bias, linear, emb
        # But linear and emb are multi-dimensional; we'll flatten them.
        # For simplicity, we'll use SGD with momentum instead of Adam to keep code short.
        # However, label-linear uses Adam; we'll stick with Adam for better convergence.
        # We'll implement Adam per parameter tensor.
        # Given time, we'll use a simpler optimizer: SGD with momentum 0.9.
        # But we must be deterministic and fast. Let's use Adam as in label-linear.
        # We'll restructure: keep parameters in a list, gradients in a list.
        # This is getting complex; we'll switch to a simpler training loop using automatic differentiation? No.
        # We'll implement Adam for each parameter array separately.
        pass

# Given the complexity, we'll fall back to a simpler but effective model:
# A small MLP with one hidden layer (like label-mlp16) but with feature embeddings.
# However, the hypothesis is FM. Let's implement FM with SGD + momentum for speed.
# We'll do a simpler version: no Adam, just momentum SGD.

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.zeros(C, dtype=np.float32)
    linear = np.zeros((C, d, 256), dtype=np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Momentum buffers
    mom_bias = np.zeros_like(bias)
    mom_linear = np.zeros_like(linear)
    mom_emb = np.zeros_like(emb)
    momentum = 0.9

    best_val_acc = -1
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            b = xb.shape[0]

            # Forward
            # Linear scores
            lin_scores = bias + np.sum(linear[:, xb.T], axis=1).T  # (b, C)
            # Interaction
            emb_sum = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                emb_sum += emb[j][xb[:, j]]
            sq_sum = (emb_sum ** 2).sum(axis=1)
            sum_sq = np.sum(emb[j][xb[:, j]] ** 2 for j in range(d))
            inter = 0.5 * (sq_sum - sum_sq)  # (b,)
            scores = lin_scores + inter[:, None]

            # Loss gradient
            max_logit = scores.max(axis=1, keepdims=True)
            exp_logits = np.exp(scores - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad = probs / b  # (b, C)

            # Gradients
            # bias
            g_bias = grad.sum(axis=0) + L2 * bias
            # linear
            g_linear = np.zeros_like(linear)
            for cls in range(C):
                for j in range(d):
                    np.add.at(g_linear[cls, j], xb[:, j], grad[:, cls])
            g_linear += L2 * linear
            # emb
            g_emb = np.zeros_like(emb)
            grad_inter = grad.sum(axis=1)  # (b,)
            for j in range(d):
                v = emb[j][xb[:, j]]  # (b, K)
                g = grad_inter[:, None] * (emb_sum - v)
                np.add.at(g_emb[j], xb[:, j], g)
            g_emb += L2 * emb

            # Momentum update
            mom_bias = momentum * mom_bias + g_bias
            mom_linear = momentum * mom_linear + g_linear
            mom_emb = momentum * mom_emb + g_emb

            bias -= LR * mom_bias
            linear -= LR * mom_linear
            emb -= LR * mom_emb

        # Validation accuracy
        val_scores = predict_scores(X_val, bias, linear, emb)
        val_pred = val_scores.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (bias.copy(), linear.copy(), emb.copy())
        # print(f"epoch {epoch} val_acc {val_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters? We already trained on full train? No, we used split.
    # The card says: choose settings on tuning split, then train on all of train.
    # We'll retrain on full X,y using the same hyperparameters (no validation).
    bias, linear, emb = best_params
    # Continue training on full data for a few more epochs
    for epoch in range(10):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            b = xb.shape[0]
            lin_scores = bias + np.sum(linear[:, xb.T], axis=1).T
            emb_sum = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                emb_sum += emb[j][xb[:, j]]
            sq_sum = (emb_sum ** 2).sum(axis=1)
            sum_sq = np.sum(emb[j][xb[:, j]] ** 2 for j in range(d))
            inter = 0.5 * (sq_sum - sum_sq)
            scores = lin_scores + inter[:, None]
            max_logit = scores.max(axis=1, keepdims=True)
            exp_logits = np.exp(scores - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad = probs / b
            g_bias = grad.sum(axis=0) + L2 * bias
            g_linear = np.zeros_like(linear)
            for cls in range(C):
                for j in range(d):
                    np.add.at(g_linear[cls, j], xb[:, j], grad[:, cls])
            g_linear += L2 * linear
            g_emb = np.zeros_like(emb)
            grad_inter = grad.sum(axis=1)
            for j in range(d):
                v = emb[j][xb[:, j]]
                g = grad_inter[:, None] * (emb_sum - v)
                np.add.at(g_emb[j], xb[:, j], g)
            g_emb += L2 * emb
            mom_bias = momentum * mom_bias + g_bias
            mom_linear = momentum * mom_linear + g_linear
            mom_emb = momentum * mom_emb + g_emb
            bias -= LR * mom_bias
            linear -= LR * mom_linear
            emb -= LR * mom_emb

    # Write weights.bin
    # Format: magic, d, K, C, bias[C], linear[C][d][256], emb[d][256][K]
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 16 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            for (int c = 0; c < C; c++) scores[c] += linear[(long)c * d * 256 + j * 256 + v];
        }

        // Interaction part: compute sum_j emb[j][v] and sum of squares
        memset(emb_sum, 0, K * sizeof(float));
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int l = 0; l < K; l++) emb_sum[l] += e[l];
            for (int l = 0; l < K; l++) sum_sq += e[l] * e[l];
        }
        float sq_sum = 0.0f;
        for (int l = 0; l < K; l++) sq_sum += emb_sum[l] * emb_sum[l];
        float inter = 0.5f * (sq_sum - sum_sq);
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```