```hypothesis
Family: label-posemb (shared token embeddings + positional embeddings, optional hidden layer).
Why: The linear model uses separate one-hot encodings per position (16*256 features), which ignores the fact that the same byte value at different positions may have similar predictive value. Sharing a single token embedding matrix across positions reduces parameters and adds inductive bias, while positional embeddings preserve order information. This should generalize better on the small tinyshakespeare dataset and beat label-linear's 33.75% accuracy.
Failure indication: If dev accuracy is ≤ 0.3375 or inference cost exceeds label-linear by >2x, the shared embedding hypothesis does not hold for this task.
```

```python
"""label-posemb: shared token embeddings + positional embeddings, optional one-hidden-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights format (float32 little-endian):
  magic(0x50454D42)  d  D  H  C
  token_emb[256*D]  pos_emb[d*D]
  if H>0: W1[D*H] b1[H] W2[H*C] b2[C]
  else:   W_out[D*C] b_out[C]
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning (will be selected on validation split)
GRID = [
    {"D": 16, "H": 0, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"D": 32, "H": 0, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"D": 64, "H": 0, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"D": 32, "H": 32, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 30},
    {"D": 64, "H": 64, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 30},
]
SEED = 1
VAL_FRACTION = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # (N, C)


def evaluate(X, y, params, D, H, C):
    token_emb, pos_emb = params[0], params[1]
    n = X.shape[0]
    # Compute summed embeddings: (n, D)
    summed = np.zeros((n, D), dtype=np.float32)
    for j in range(X.shape[1]):
        summed += token_emb[X[:, j]] + pos_emb[j]
    if H == 0:
        W_out, b_out = params[2], params[3]
        logits = summed @ W_out + b_out
    else:
        W1, b1, W2, b2 = params[2], params[3], params[4], params[5]
        hidden = np.maximum(summed @ W1 + b1, 0)
        logits = hidden @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def train_one_config(X_train, y_train, X_val, y_val, cfg, d, C):
    D, H = cfg["D"], cfg["H"]
    lr, L2, batch, epochs = cfg["lr"], cfg["L2"], cfg["batch"], cfg["epochs"]
    rng = np.random.default_rng(SEED)
    n_train = X_train.shape[0]

    # Initialize parameters
    token_emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.01, (d, D))).astype(np.float32)
    if H == 0:
        W_out = (rng.normal(0, math.sqrt(2.0 / D), (D, C))).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [token_emb, pos_emb, W_out, b_out]
        param_shapes = [(256, D), (d, D), (D, C), (C,)]
    else:
        W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [token_emb, pos_emb, W1, b1, W2, b2]
        param_shapes = [(256, D), (d, D), (D, H), (H,), (H, C), (C,)]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = order[s:s + batch]
            xb, yb = X_train[idx], y_train[idx]
            bsz = xb.shape[0]

            # Forward
            summed = np.zeros((bsz, D), dtype=np.float32)
            for j in range(d):
                summed += token_emb[xb[:, j]] + pos_emb[j]
            if H == 0:
                logits = summed @ W_out + b_out
            else:
                hidden = np.maximum(summed @ W1 + b1, 0)
                logits = hidden @ W2 + b2

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)

            # Backward
            if H == 0:
                grad_W_out = summed.T @ grad_logits + L2 * W_out
                grad_b_out = grad_logits.sum(axis=0)
                grad_summed = grad_logits @ W_out.T
                grad_token_emb = np.zeros_like(token_emb)
                grad_pos_emb = np.zeros_like(pos_emb)
                for j in range(d):
                    np.add.at(grad_token_emb, xb[:, j], grad_summed)
                    grad_pos_emb[j] += grad_summed.sum(axis=0)
                grads = [grad_token_emb, grad_pos_emb, grad_W_out, grad_b_out]
            else:
                grad_W2 = hidden.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(axis=0)
                grad_hidden = grad_logits @ W2.T
                grad_hidden_pre = grad_hidden * (hidden > 0)
                grad_W1 = summed.T @ grad_hidden_pre + L2 * W1
                grad_b1 = grad_hidden_pre.sum(axis=0)
                grad_summed = grad_hidden_pre @ W1.T
                grad_token_emb = np.zeros_like(token_emb)
                grad_pos_emb = np.zeros_like(pos_emb)
                for j in range(d):
                    np.add.at(grad_token_emb, xb[:, j], grad_summed)
                    grad_pos_emb[j] += grad_summed.sum(axis=0)
                grads = [grad_token_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_acc = evaluate(X_val, y_val, params, D, H, C)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_all.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, X_val = X_all[:train_size], X_all[train_size:]
    y_train, y_val = y_all[:train_size], y_all[train_size:]

    # Grid search on validation split
    best_cfg = None
    best_val_acc = -1.0
    best_params = None
    for cfg in GRID:
        val_acc, params = train_one_config(X_train, y_train, X_val, y_val, cfg, d, C)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params

    # Retrain on all data with best config
    D, H = best_cfg["D"], best_cfg["H"]
    lr, L2, batch, epochs = best_cfg["lr"], best_cfg["L2"], best_cfg["batch"], best_cfg["epochs"] * 2  # more epochs
    rng = np.random.default_rng(SEED)

    # Re-initialize with best config (deterministic)
    token_emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.01, (d, D))).astype(np.float32)
    if H == 0:
        W_out = (rng.normal(0, math.sqrt(2.0 / D), (D, C))).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [token_emb, pos_emb, W_out, b_out]
    else:
        W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [token_emb, pos_emb, W1, b1, W2, b2]

    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X_all[idx], y_all[idx]
            bsz = xb.shape[0]

            summed = np.zeros((bsz, D), dtype=np.float32)
            for j in range(d):
                summed += token_emb[xb[:, j]] + pos_emb[j]
            if H == 0:
                logits = summed @ W_out + b_out
            else:
                hidden = np.maximum(summed @ W1 + b1, 0)
                logits = hidden @ W2 + b2

            grad_logits = softmax_cross_entropy_grad(logits, yb)

            if H == 0:
                grad_W_out = summed.T @ grad_logits + L2 * W_out
                grad_b_out = grad_logits.sum(axis=0)
                grad_summed = grad_logits @ W_out.T
                grad_token_emb = np.zeros_like(token_emb)
                grad_pos_emb = np.zeros_like(pos_emb)
                for j in range(d):
                    np.add.at(grad_token_emb, xb[:, j], grad_summed)
                    grad_pos_emb[j] += grad_summed.sum(axis=0)
                grads = [grad_token_emb, grad_pos_emb, grad_W_out, grad_b_out]
            else:
                grad_W2 = hidden.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(axis=0)
                grad_hidden = grad_logits @ W2.T
                grad_hidden_pre = grad_hidden * (hidden > 0)
                grad_W1 = summed.T @ grad_hidden_pre + L2 * W1
                grad_b1 = grad_hidden_pre.sum(axis=0)
                grad_summed = grad_hidden_pre @ W1.T
                grad_token_emb = np.zeros_like(token_emb)
                grad_pos_emb = np.zeros_like(pos_emb)
                for j in range(d):
                    np.add.at(grad_token_emb, xb[:, j], grad_summed)
                    grad_pos_emb[j] += grad_summed.sum(axis=0)
                grads = [grad_token_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic = 0x50454D42 ('PEMB' in little-endian)
    header = struct.pack("<5i", 0x50454D42, d, D, H, C)
    out = header
    out += params[0].astype("<f4").tobytes()  # token_emb
    out += params[1].astype("<f4").tobytes()  # pos_emb
    if H == 0:
        out += params[2].astype("<f4").tobytes()  # W_out
        out += params[3].astype("<f4").tobytes()  # b_out
    else:
        out += params[2].astype("<f4").tobytes()  # W1
        out += params[3].astype("<f4").tobytes()  # b1
        out += params[4].astype("<f4").tobytes()  # W2
        out += params[5].astype("<f4").tobytes()  # b2

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-posemb inference: shared token embeddings + positional embeddings, optional one-hidden-layer MLP.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte (class index 0..C-1). */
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
    if (nw < 20 || hd[0] != 0x50454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 20;
    expected += (size_t)256 * D * sizeof(float);   // token_emb
    expected += (size_t)d * D * sizeof(float);     // pos_emb
    if (H == 0) {
        expected += (size_t)D * C * sizeof(float); // W_out
        expected += (size_t)C * sizeof(float);     // b_out
    } else {
        expected += (size_t)D * H * sizeof(float); // W1
        expected += (size_t)H * sizeof(float);     // b1
        expected += (size_t)H * C * sizeof(float); // W2
        expected += (size_t)C * sizeof(float);     // b2
    }
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *token_emb = p; p += 256 * D;
    const float *pos_emb = p; p += d * D;
    const float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL;
    const float *W_out = NULL, *b_out = NULL;
    if (H == 0) {
        W_out = p; p += D * C;
        b_out = p; p += C;
    } else {
        W1 = p; p += D * H;
        b1 = p; p += H;
        W2 = p; p += H * C;
        b2 = p; p += C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = (float *)malloc(sizeof(float) * D);
    float *hidden = H ? (float *)malloc(sizeof(float) * H) : NULL;
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // summed = sum_j (token_emb[xi[j]] + pos_emb[j])
        memset(summed, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *te = token_emb + xi[j] * D;
            const float *pe = pos_emb + j * D;
            for (int v = 0; v < D; v++) summed[v] += te[v] + pe[v];
        }

        if (H == 0) {
            // logits = summed @ W_out + b_out
            for (int c = 0; c < C; c++) {
                float acc = b_out[c];
                for (int v = 0; v < D; v++) acc += summed[v] * W_out[v * C + c];
                logits[c] = acc;
            }
        } else {
            // hidden = ReLU(summed @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float acc = b1[h];
                for (int v = 0; v < D; v++) acc += summed[v] * W1[v * H + h];
                hidden[h] = acc > 0.0f ? acc : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
                logits[c] = acc;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(summed); free(hidden); free(logits);
    return 0;
}
```