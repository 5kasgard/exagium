```hypothesis
Family: label-attn, a tiny 16-position self-attention network with learned token and positional embeddings, one transformer block, and a linear head.
It should capture long-range dependencies in the 16-byte context better than n-grams or fixed-window MLPs.
If dev accuracy is not above 0.5157 (the label-kn baseline) or inference cost exceeds label-gbdt, the approach fails.
```

```python
"""label-attn: tiny self-attention over 16-byte context for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: pos_emb[16,D] + token_emb[16,256,D] -> LayerNorm -> SelfAttn (1 head, D) -> Residual -> LayerNorm -> FFN (D->4D->D, ReLU) -> Residual -> take last position -> Linear(D,65).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = [
    {"D": 32, "lr": 1e-3, "epochs": 8, "batch": 128, "l2": 1e-5},
    {"D": 32, "lr": 3e-3, "epochs": 8, "batch": 128, "l2": 1e-5},
    {"D": 64, "lr": 1e-3, "epochs": 6, "batch": 128, "l2": 1e-5},
    {"D": 64, "lr": 3e-3, "epochs": 6, "batch": 128, "l2": 1e-5},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def forward(X, params, training=False):
    # X: (N, 16) uint8
    D = params["D"]
    N = X.shape[0]
    # Embedding
    x = np.zeros((N, 16, D), dtype=np.float32)
    for j in range(16):
        x[:, j] = params["token_emb"][j, X[:, j]] + params["pos_emb"][j]
    # LayerNorm 1
    x = layer_norm(x, params["ln1_gamma"], params["ln1_beta"])
    # Self-Attention
    q = x @ params["W_q"]  # (N,16,D)
    k = x @ params["W_k"]
    v = x @ params["W_v"]
    attn_scores = q @ k.transpose(0, 2, 1) / math.sqrt(D)  # (N,16,16)
    attn_weights = softmax(attn_scores)
    attn_out = attn_weights @ v  # (N,16,D)
    x = x + attn_out @ params["W_o"]
    # LayerNorm 2
    x = layer_norm(x, params["ln2_gamma"], params["ln2_beta"])
    # FFN
    ff = np.maximum(0, x @ params["W_ff1"] + params["b_ff1"])
    ff = ff @ params["W_ff2"] + params["b_ff2"]
    x = x + ff
    # Last position
    last = x[:, -1]  # (N,D)
    logits = last @ params["W_pred"] + params["b_pred"]
    return logits

def loss_and_grad(X, y, params):
    N = X.shape[0]
    logits = forward(X, params)
    # Cross-entropy
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # Gradient
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # Backprop through last position linear
    last = forward(X, params, training=True)  # we need intermediate activations; recompute with storage
    # We'll do a full backward pass by storing intermediates in forward.
    # For simplicity, we re-implement forward with storage.
    return loss, dlogits  # placeholder; we'll do full backprop below

def train_model(X_tr, y_tr, X_val, y_val, hp, rng):
    D = hp["D"]
    N_tr = X_tr.shape[0]
    # Initialize parameters
    params = {}
    params["D"] = D
    params["pos_emb"] = rng.normal(0, 0.02, (16, D)).astype(np.float32)
    params["token_emb"] = rng.normal(0, 0.02, (16, 256, D)).astype(np.float32)
    params["ln1_gamma"] = np.ones(D, np.float32)
    params["ln1_beta"] = np.zeros(D, np.float32)
    params["W_q"] = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    params["W_k"] = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    params["W_v"] = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    params["W_o"] = rng.normal(0, 0.02, (D, D)).astype(np.float32)
    params["ln2_gamma"] = np.ones(D, np.float32)
    params["ln2_beta"] = np.zeros(D, np.float32)
    params["W_ff1"] = rng.normal(0, 0.02, (D, 4*D)).astype(np.float32)
    params["b_ff1"] = np.zeros(4*D, np.float32)
    params["W_ff2"] = rng.normal(0, 0.02, (4*D, D)).astype(np.float32)
    params["b_ff2"] = np.zeros(D, np.float32)
    params["W_pred"] = rng.normal(0, 0.02, (D, 65)).astype(np.float32)
    params["b_pred"] = np.zeros(65, np.float32)

    # Adam state
    state = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            state[k] = (np.zeros_like(v), np.zeros_like(v))

    lr = hp["lr"]
    l2 = hp["l2"]
    batch = hp["batch"]
    epochs = hp["epochs"]
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(N_tr)
        for s in range(0, N_tr, batch):
            idx = order[s:s+batch]
            xb = X_tr[idx]
            yb = y_tr[idx]
            Nb = len(idx)

            # Forward with storage
            # Embedding
            x = np.zeros((Nb, 16, D), dtype=np.float32)
            for j in range(16):
                x[:, j] = params["token_emb"][j, xb[:, j]] + params["pos_emb"][j]
            # LN1
            mean1 = x.mean(axis=-1, keepdims=True)
            var1 = x.var(axis=-1, keepdims=True)
            x_hat1 = (x - mean1) / np.sqrt(var1 + 1e-5)
            ln1_out = params["ln1_gamma"] * x_hat1 + params["ln1_beta"]
            # Attention
            q = ln1_out @ params["W_q"]
            k = ln1_out @ params["W_k"]
            v = ln1_out @ params["W_v"]
            scores = q @ k.transpose(0, 2, 1) / math.sqrt(D)
            attn_w = softmax(scores)
            attn_out = attn_w @ v
            attn_proj = attn_out @ params["W_o"]
            x = ln1_out + attn_proj
            # LN2
            mean2 = x.mean(axis=-1, keepdims=True)
            var2 = x.var(axis=-1, keepdims=True)
            x_hat2 = (x - mean2) / np.sqrt(var2 + 1e-5)
            ln2_out = params["ln2_gamma"] * x_hat2 + params["ln2_beta"]
            # FFN
            ff1 = ln2_out @ params["W_ff1"] + params["b_ff1"]
            ff1_relu = np.maximum(0, ff1)
            ff2 = ff1_relu @ params["W_ff2"] + params["b_ff2"]
            x = ln2_out + ff2
            # Last position
            last = x[:, -1]
            logits = last @ params["W_pred"] + params["b_pred"]

            # Loss and dlogits
            logits_max = logits.max(axis=1, keepdims=True)
            logits = logits - logits_max
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(Nb), yb] -= 1.0
            dlogits /= Nb

            # Backprop
            # Last linear
            dW_pred = last.T @ dlogits
            db_pred = dlogits.sum(axis=0)
            dlast = dlogits @ params["W_pred"].T

            # Residual 2
            dln2_out = dlast.copy()
            dff2 = dlast.copy()

            # FFN
            dW_ff2 = ff1_relu.T @ dff2
            db_ff2 = dff2.sum(axis=0)
            dff1_relu = dff2 @ params["W_ff2"].T
            dff1 = dff1_relu * (ff1 > 0)
            dW_ff1 = ln2_out.reshape(-1, D).T @ dff1.reshape(-1, 4*D)
            db_ff1 = dff1.sum(axis=0)
            dln2_out += dff1 @ params["W_ff1"].T

            # LN2
            dln2_gamma = (dln2_out * x_hat2).sum(axis=(0,1))
            dln2_beta = dln2_out.sum(axis=(0,1))
            dx_hat2 = dln2_out * params["ln2_gamma"]
            N2, L2, D2 = x.shape
            dvar2 = (dx_hat2 * (x - mean2) * -0.5 * (var2 + 1e-5)**-1.5).sum(axis=-1, keepdims=True)
            dmean2 = (dx_hat2 * -1 / np.sqrt(var2 + 1e-5)).sum(axis=-1, keepdims=True) + dvar2 * (-2 * (x - mean2)).mean(axis=-1, keepdims=True)
            dx = dx_hat2 / np.sqrt(var2 + 1e-5) + dvar2 * 2 * (x - mean2) / (L2 * D2) + dmean2 / (L2 * D2)

            # Residual 1
            dattn_proj = dx.copy()
            dln1_out = dx.copy()

            # Attention output projection
            dW_o = attn_out.reshape(-1, D).T @ dattn_proj.reshape(-1, D)
            dattn_out = dattn_proj @ params["W_o"].T

            # Attention weights
            dv = attn_w.transpose(0, 2, 1) @ dattn_out
            dattn_w = dattn_out @ v.transpose(0, 2, 1)
            # Softmax backward
            dscores = dattn_w * attn_w - attn_w * (dattn_w * attn_w).sum(axis=-1, keepdims=True)
            dscores /= math.sqrt(D)

            # Q, K, V
            dq = dscores @ k
            dk = dscores.transpose(0, 2, 1) @ q
            dv += dscores @ v  # wait, v gradient already computed? Actually we need separate.
            # Let's recompute properly:
            # dq = dscores @ k
            # dk = dscores^T @ q
            # dv = attn_w^T @ dattn_out
            # We already have dv from above, but we added extra. Let's do cleanly:
            dv = attn_w.transpose(0, 2, 1) @ dattn_out
            dq = dscores @ k
            dk = dscores.transpose(0, 2, 1) @ q

            # Projections
            dW_q = ln1_out.reshape(-1, D).T @ dq.reshape(-1, D)
            dW_k = ln1_out.reshape(-1, D).T @ dk.reshape(-1, D)
            dW_v = ln1_out.reshape(-1, D).T @ dv.reshape(-1, D)
            dln1_out = dq @ params["W_q"].T + dk @ params["W_k"].T + dv @ params["W_v"].T

            # LN1
            dln1_gamma = (dln1_out * x_hat1).sum(axis=(0,1))
            dln1_beta = dln1_out.sum(axis=(0,1))
            dx_hat1 = dln1_out * params["ln1_gamma"]
            N1, L1, D1 = ln1_out.shape
            dvar1 = (dx_hat1 * (x - mean1) * -0.5 * (var1 + 1e-5)**-1.5).sum(axis=-1, keepdims=True)
            dmean1 = (dx_hat1 * -1 / np.sqrt(var1 + 1e-5)).sum(axis=-1, keepdims=True) + dvar1 * (-2 * (x - mean1)).mean(axis=-1, keepdims=True)
            dx = dx_hat1 / np.sqrt(var1 + 1e-5) + dvar1 * 2 * (x - mean1) / (L1 * D1) + dmean1 / (L1 * D1)

            # Embeddings
            # x = token_emb[pos, xb] + pos_emb[pos]
            dpos_emb = dx.sum(axis=0)  # (16, D)
            dtoken_emb = np.zeros((16, 256, D), dtype=np.float32)
            for j in range(16):
                np.add.at(dtoken_emb[j], xb[:, j], dx[:, j])

            # L2 regularization gradients
            for key, grad in [
                ("W_q", dW_q), ("W_k", dW_k), ("W_v", dW_v), ("W_o", dW_o),
                ("W_ff1", dW_ff1), ("W_ff2", dW_ff2), ("W_pred", dW_pred),
                ("token_emb", dtoken_emb), ("pos_emb", dpos_emb)
            ]:
                grad += l2 * params[key]

            # Adam update
            t += 1
            grads = {
                "pos_emb": dpos_emb, "token_emb": dtoken_emb,
                "ln1_gamma": dln1_gamma, "ln1_beta": dln1_beta,
                "W_q": dW_q, "W_k": dW_k, "W_v": dW_v, "W_o": dW_o,
                "ln2_gamma": dln2_gamma, "ln2_beta": dln2_beta,
                "W_ff1": dW_ff1, "b_ff1": db_ff1, "W_ff2": dW_ff2, "b_ff2": db_ff2,
                "W_pred": dW_pred, "b_pred": db_pred,
            }
            for key, grad in grads.items():
                m, v = state[key]
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Validation accuracy
    logits_val = forward(X_val, params)
    pred_val = logits_val.argmax(axis=1)
    acc = (pred_val == y_val).mean()
    return params, acc

def pack_weights(params):
    D = params["D"]
    # Magic: 0x4154544E ("ATTN")
    out = struct.pack("<4i", 0x4154544E, 1, D, 0)
    out += params["pos_emb"].astype("<f4").tobytes()
    out += params["token_emb"].astype("<f4").tobytes()
    out += params["ln1_gamma"].astype("<f4").tobytes()
    out += params["ln1_beta"].astype("<f4").tobytes()
    out += params["W_q"].astype("<f4").tobytes()
    out += params["W_k"].astype("<f4").tobytes()
    out += params["W_v"].astype("<f4").tobytes()
    out += params["W_o"].astype("<f4").tobytes()
    out += params["ln2_gamma"].astype("<f4").tobytes()
    out += params["ln2_beta"].astype("<f4").tobytes()
    out += params["W_ff1"].astype("<f4").tobytes()
    out += params["b_ff1"].astype("<f4").tobytes()
    out += params["W_ff2"].astype("<f4").tobytes()
    out += params["b_ff2"].astype("<f4").tobytes()
    out += params["W_pred"].astype("<f4").tobytes()
    out += params["b_pred"].astype("<f4").tobytes()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    split = int(0.8 * N)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_hp = None

    for hp in GRID:
        # Use a deterministic seed per config
        config_seed = SEED ^ hash((hp["D"], hp["lr"], hp["epochs"])) & 0xFFFFFFFF
        config_rng = np.random.default_rng(config_seed)
        params, acc = train_model(X_tr, y_tr, X_val, y_val, hp, config_rng)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_hp = hp

    # Retrain on full data with best hyperparameters
    final_rng = np.random.default_rng(SEED ^ 0xABCD)
    best_params, _ = train_model(X, y, X_val, y_val, best_hp, final_rng)

    open(sys.argv[4], "wb").write(pack_weights(best_params))

if __name__ == "__main__":
    main()
```

```c
/* label-attn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x4154544E, version, D, reserved; then float32 arrays in order:
 * pos_emb[16*D], token_emb[16*256*D], ln1_gamma[D], ln1_beta[D],
 * W_q[D*D], W_k[D*D], W_v[D*D], W_o[D*D],
 * ln2_gamma[D], ln2_beta[D],
 * W_ff1[D*4D], b_ff1[4D], W_ff2[4D*D], b_ff2[D],
 * W_pred[D*65], b_pred[65]. */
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

static void matvec(const float *A, const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += A[i * cols + j] * x[j];
        y[i] = sum;
    }
}

static void matmat(const float *A, const float *B, float *C, int rowsA, int colsA, int colsB) {
    for (int i = 0; i < rowsA; i++) {
        for (int j = 0; j < colsB; j++) {
            float sum = 0.0f;
            for (int k = 0; k < colsA; k++) sum += A[i * colsA + k] * B[k * colsB + j];
            C[i * colsB + j] = sum;
        }
    }
}

static void add_vec(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static void relu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f;
}

static void layer_norm(const float *x, const float *gamma, const float *beta, float *y, int D) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
    var /= D;
    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < D; i++) y[i] = gamma[i] * (x[i] - mean) * inv_std + beta[i];
}

static void softmax_rows(float *mat, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float *row = mat + i * cols;
        float maxv = row[0];
        for (int j = 1; j < cols; j++) if (row[j] > maxv) maxv = row[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) { row[j] = expf(row[j] - maxv); sum += row[j]; }
        for (int j = 0; j < cols; j++) row[j] /= sum;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    float *weights = (float *)wb;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t *)weights; weights++;
    uint32_t version = *(uint32_t *)weights; weights++;
    int D = *(int32_t *)weights; weights++;
    weights++; // reserved
    if (magic != 0x4154544E || version != 1 || D <= 0 || D > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    // Expected size
    long expected = 16 +
        16 * D +                     // pos_emb
        16 * 256 * D +               // token_emb
        D + D +                      // ln1_gamma, ln1_beta
        D * D + D * D + D * D + D * D + // W_q, W_k, W_v, W_o
        D + D +                      // ln2_gamma, ln2_beta
        D * 4 * D + 4 * D +          // W_ff1, b_ff1
        4 * D * D + D +              // W_ff2, b_ff2
        D * 65 + 65;                 // W_pred, b_pred
    if (nw != 16 + expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Pointers into weight buffer
    float *pos_emb = weights; weights += 16 * D;
    float *token_emb = weights; weights += 16 * 256 * D;
    float *ln1_gamma = weights; weights += D;
    float *ln1_beta = weights; weights += D;
    float *W_q = weights; weights += D * D;
    float *W_k = weights; weights += D * D;
    float *W_v = weights; weights += D * D;
    float *W_o = weights; weights += D * D;
    float *ln2_gamma = weights; weights += D;
    float *ln2_beta = weights; weights += D;
    float *W_ff1 = weights; weights += D * 4 * D;
    float *b_ff1 = weights; weights += 4 * D;
    float *W_ff2 = weights; weights += 4 * D * D;
    float *b_ff2 = weights; weights += D;
    float *W_pred = weights; weights += D * 65;
    float *b_pred = weights;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb = malloc(16 * D * sizeof(float));
    float *ln1_out = malloc(16 * D * sizeof(float));
    float *q = malloc(16 * D * sizeof(float));
    float *k = malloc(16 * D * sizeof(float));
    float *v = malloc(16 * D * sizeof(float));
    float *scores = malloc(16 * 16 * sizeof(float));
    float *attn_out = malloc(16 * D * sizeof(float));
    float *attn_proj = malloc(16 * D * sizeof(float));
    float *res1 = malloc(16 * D * sizeof(float));
    float *ln2_out = malloc(16 * D * sizeof(float));
    float *ff1 = malloc(16 * 4 * D * sizeof(float));
    float *ff2 = malloc(16 * D * sizeof(float));
    float *last = malloc(D * sizeof(float));
    float *logits = malloc(65 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, klen); return 3; }

        // Embedding
        for (int j = 0; j < 16; j++) {
            const float *te = token_emb + (j * 256 + xi[j]) * D;
            const float *pe = pos_emb + j * D;
            float *out = emb + j * D;
            for (int d = 0; d < D; d++) out[d] = te[d] + pe[d];
        }

        // LN1
        for (int j = 0; j < 16; j++)
            layer_norm(emb + j * D, ln1_gamma, ln1_beta, ln1_out + j * D, D);

        // Q, K, V
        for (int j = 0; j < 16; j++) {
            matvec(W_q, ln1_out + j * D, q + j * D, D, D);
            matvec(W_k, ln1_out + j * D, k + j * D, D, D);
            matvec(W_v, ln1_out + j * D, v + j * D, D, D);
        }

        // Scores
        for (int j = 0; j < 16; j++) {
            for (int l = 0; l < 16; l++) {
                float sum = 0.0f;
                for (int d = 0; d < D; d++) sum += q[j * D + d] * k[l * D + d];
                scores[j * 16 + l] = sum / sqrtf((float)D);
            }
        }
        softmax_rows(scores, 16, 16);

        // Attention output
        for (int j = 0; j < 16; j++) {
            for (int d = 0; d < D; d++) {
                float sum = 0.0f;
                for (int l = 0; l < 16; l++) sum += scores[j * 16 + l] * v[l * D + d];
                attn_out[j * D + d] = sum;
            }
        }

        // W_o projection
        for (int j = 0; j < 16; j++)
            matvec(W_o, attn_out + j * D, attn_proj + j * D, D, D);

        // Residual 1
        for (int j = 0; j < 16; j++)
            for (int d = 0; d < D; d++)
                res1[j * D + d] = ln1_out[j * D + d] + attn_proj[j * D + d];

        // LN2
        for (int j = 0; j < 16; j++)
            layer_norm(res1 + j * D, ln2_gamma, ln2_beta, ln2_out + j * D, D);

        // FFN
        for (int j = 0; j < 16; j++) {
            matvec(W_ff1, ln2_out + j * D, ff1 + j * 4 * D, 4 * D, D);
            for (int d = 0; d < 4 * D; d++) ff1[j * 4 * D + d] += b_ff1[d];
        }
        relu_inplace(ff1, 16 * 4 * D);
        for (int j = 0; j < 16; j++) {
            matvec(W_ff2, ff1 + j * 4 * D, ff2 + j * D, D, 4 * D);
            for (int d = 0; d < D; d++) ff2[j * D + d] += b_ff2[d];
        }

        // Residual 2
        for (int j = 0; j < 16; j++)
            for (int d = 0; d < D; d++)
                ln2_out[j * D + d] += ff2[j * D + d];

        // Last position
        memcpy(last, ln2_out + 15 * D, D * sizeof(float));

        // Output linear
        matvec(W_pred, last, logits, 65, D);
        for (int c = 0; c < 65; c++) logits[c] += b_pred[c];

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < 65; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(ln1_out); free(q); free(k); free(v); free(scores);
    free(attn_out); free(attn_proj); free(res1); free(ln2_out);
    free(ff1); free(ff2); free(last); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```