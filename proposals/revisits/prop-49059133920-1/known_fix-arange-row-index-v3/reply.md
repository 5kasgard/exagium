```hypothesis
We propose label-fm: a factorization-machine augmented linear model that adds pairwise interactions between the 16 context positions via low-rank factorized embeddings. This captures local n-gram statistics (like a 2-gram model) while retaining the O(d·k) inference speed of a linear model (k=factors). On this character-level task, pairwise interactions should recover much of the predictive power of higher-order n-grams (label-kn dev 0.5157) at a fraction of the CPU cost. If dev accuracy does not exceed 0.5157 or inference cost exceeds label-linear (7360 Ir/item) by more than 2×, the hypothesis fails.
```

```python
"""Factorization Machine + linear model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position per-byte linear embeddings (like label-linear) plus
a factorization machine with F factors that models all pairwise position interactions.
Hidden size H (0 = linear logits). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x464D4C31, int32 d,H,C,F; float32 T_lin[d*256*W], b1[W], V[d*256*F], U[F*W],
and if H>0: W2[H*C], b2[C] (W=H if H>0 else C)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
H = 32          # hidden size (0 for linear)
F = 16          # number of FM factors
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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

    # Split: last 20% for tuning (validation), first 80% for training during tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_train = X_train.shape[0]

    # We'll just train on all data with fixed H,F (could grid-search here but omitted for brevity)
    # Use all data for final training
    X_all, y_all = X, y
    n_all = n

    rng = np.random.default_rng(SEED)
    W = H if H > 0 else C

    # Initialize parameters
    # Linear embeddings T_lin[d, 256, W]
    T_lin = (rng.normal(0, math.sqrt(2.0 / (d * 256)), (d, 256, W))).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    # FM embeddings V[d, 256, F]
    V = (rng.normal(0, 0.01, (d, 256, F))).astype(np.float32)
    # FM weights U[F, W]
    U = (rng.normal(0, math.sqrt(2.0 / F), (F, W))).astype(np.float32)
    if H > 0:
        W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [T_lin, b1, V, U, W2, b2]
    else:
        params = [T_lin, b1, V, U]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch, params):
        T_lin, b1, V, U = params[:4]
        batch_size = X_batch.shape[0]
        # Linear part: (batch, W)
        lin = b1 + np.sum(T_lin[np.arange(d), X_batch.T, :].transpose(1,0,2), axis=1)  # sum over positions
        # FM part
        # V_j for each position: (batch, F) per position
        V_vals = V[np.arange(d), X_batch.T, :].transpose(1,0,2)  # (batch, d, F)
        sum_V = np.sum(V_vals, axis=1)          # (batch, F)
        sum_sq_V = np.sum(V_vals ** 2, axis=1)  # (batch, F)
        interaction = sum_V ** 2 - sum_sq_V     # (batch, F)
        fm = interaction @ U                    # (batch, W)
        hidden_pre = lin + fm
        if H > 0:
            W2, b2 = params[4], params[5]
            hidden = np.maximum(hidden_pre, 0)
            logits = b2 + hidden @ W2
            return logits, hidden, hidden_pre, interaction, V_vals
        else:
            logits = hidden_pre
            return logits, hidden_pre, None, interaction, V_vals

    def loss_and_grad(X_batch, y_batch, params):
        T_lin, b1, V, U = params[:4]
        batch_size = X_batch.shape[0]
        if H > 0:
            logits, hidden, hidden_pre, interaction, V_vals = forward(X_batch, params)
            W2, b2 = params[4], params[5]
        else:
            logits, hidden_pre, _, interaction, V_vals = forward(X_batch, params)

        # Softmax cross-entropy
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        probs[np.arange(batch_size), y_batch] -= 1.0
        grad_logits = probs / batch_size  # (batch, C)

        # Gradients for output layer if H>0
        if H > 0:
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = np.sum(grad_logits, axis=0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden_pre = grad_hidden * (hidden_pre > 0)
        else:
            grad_hidden_pre = grad_logits  # (batch, C) because W=C

        # Gradients for linear embeddings T_lin and b1
        grad_b1 = np.sum(grad_hidden_pre, axis=0)
        # For each position j, we need to add grad_hidden_pre to T_lin[j, byte, :]
        # We'll accumulate using a scatter-add
        grad_T_lin = np.zeros_like(T_lin)
        for j in range(d):
            bytes_j = X_batch[:, j]
            np.add.at(grad_T_lin[j], bytes_j, grad_hidden_pre)

        # Gradients for FM part: grad_hidden_pre flows into fm = interaction @ U
        # So grad_interaction = grad_hidden_pre @ U.T  (batch, F)
        grad_interaction = grad_hidden_pre @ U.T
        # interaction = sum_V^2 - sum_sq_V
        # sum_V = sum_j V_vals[:,j,:], sum_sq_V = sum_j V_vals[:,j,:]^2
        # Let s = sum_V, q = sum_sq_V, then interaction = s^2 - q
        # d_interaction/d_s = 2*s, d_interaction/d_q = -1
        # grad_s = grad_interaction * (2 * sum_V)
        # grad_q = -grad_interaction
        grad_sum_V = grad_interaction * (2 * np.sum(V_vals, axis=1))
        grad_sum_sq_V = -grad_interaction
        # grad_V_vals[:,j,:] = grad_sum_V + 2 * V_vals[:,j,:] * grad_sum_sq_V
        grad_V_vals = grad_sum_V[:, np.newaxis, :] + 2 * V_vals * grad_sum_sq_V[:, np.newaxis, :]

        grad_V = np.zeros_like(V)
        for j in range(d):
            bytes_j = X_batch[:, j]
            np.add.at(grad_V[j], bytes_j, grad_V_vals[:, j, :])

        # Gradient for U: interaction.T @ grad_hidden_pre
        grad_U = interaction.T @ grad_hidden_pre + L2 * U

        # Add L2 to T_lin
        grad_T_lin += L2 * T_lin
        grad_V += L2 * V

        if H > 0:
            return [grad_T_lin, grad_b1, grad_V, grad_U, grad_W2, grad_b2]
        else:
            return [grad_T_lin, grad_b1, grad_V, grad_U]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    for _ in range(epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = X_all[idx], y_all[idx]
            grads = loss_and_grad(X_batch, y_batch, params)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H, C, F
    out = struct.pack("<5i", 0x464D4C31, d, H, C, F)
    out += params[0].astype("<f4").tobytes()  # T_lin
    out += params[1].astype("<f4").tobytes()  # b1
    out += params[2].astype("<f4").tobytes()  # V
    out += params[3].astype("<f4").tobytes()  # U
    if H > 0:
        out += params[4].astype("<f4").tobytes()  # W2
        out += params[5].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine + linear inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output: one byte class index (0..64).
 * Weights format: magic 0x464D4C31, int32 d,H,C,F; float32 T_lin[d*256*W], b1[W],
 * V[d*256*F], U[F*W], (if H>0) W2[H*C], b2[C] where W=H if H>0 else C. */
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    int W = H ? H : C;
    long expected = 20L + 4L * ((long)d * 256 * W + W + (long)d * 256 * F + (long)F * W);
    if (H) expected += 4L * ((long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *T_lin = (const float *)(hd + 5);
    const float *b1 = T_lin + (long)d * 256 * W;
    const float *V = b1 + W;
    const float *U = V + (long)d * 256 * F;
    const float *W2 = U + (long)F * W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * W);
    float *sum_V = (float *)malloc(sizeof(float) * F);
    float *sum_sq_V = (float *)malloc(sizeof(float) * F);
    float *interaction = (float *)malloc(sizeof(float) * F);
    float *hidden = H ? (float *)malloc(sizeof(float) * H) : NULL;
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T_lin + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        // FM part: compute interaction = (sum_V)^2 - sum_sq_V
        for (int f = 0; f < F; f++) {
            sum_V[f] = 0.0f;
            sum_sq_V[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * F;
            for (int f = 0; f < F; f++) {
                float val = v[f];
                sum_V[f] += val;
                sum_sq_V[f] += val * val;
            }
        }
        for (int f = 0; f < F; f++) {
            interaction[f] = sum_V[f] * sum_V[f] - sum_sq_V[f];
        }
        // Add interaction @ U to acc
        for (int w = 0; w < W; w++) {
            float add = 0.0f;
            for (int f = 0; f < F; f++) add += interaction[f] * U[(long)f * W + w];
            acc[w] += add;
        }

        if (H) {
            // ReLU
            for (int h = 0; h < H; h++) hidden[h] = acc[h] > 0.0f ? acc[h] : 0.0f;
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) logits[c] = acc[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```