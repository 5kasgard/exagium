```hypothesis
We propose label-gru, a tiny GRU with 64-dim embeddings and 128 hidden units trained with dropout and weight decay. Character-level language modeling benefits from sequential inductive bias; a GRU captures variable-range dependencies in the 16-byte context better than bag-of-words or tree models. If dev accuracy ≤ 0.5157, the sequential bias is insufficient for this tiny dataset and we must seek stronger priors.
```

```python
"""label-gru: GRU for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
EMB_DIM = 64
HIDDEN = 128
DROPOUT = 0.1
LR = 1e-3
WD = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def init_params(rng, vocab=256, emb_dim=EMB_DIM, hidden=HIDDEN, classes=65):
    scale = math.sqrt(3.0 / emb_dim)
    emb = rng.uniform(-scale, scale, (vocab, emb_dim)).astype(np.float32)
    # GRU weights: [W_z, W_r, W_h] each (emb_dim, hidden), [U_z, U_r, U_h] each (hidden, hidden), biases (3, hidden)
    W = rng.uniform(-scale, scale, (3, emb_dim, hidden)).astype(np.float32)
    U = rng.uniform(-scale, scale, (3, hidden, hidden)).astype(np.float32)
    b = np.zeros((3, hidden), np.float32)
    # Output layer
    scale2 = math.sqrt(3.0 / hidden)
    W_out = rng.uniform(-scale2, scale2, (hidden, classes)).astype(np.float32)
    b_out = np.zeros(classes, np.float32)
    return {"emb": emb, "W": W, "U": U, "b": b, "W_out": W_out, "b_out": b_out}

def forward(params, X, y, train=True, rng=None):
    """X: (N, 16) uint8, y: (N,) int64. Returns loss, cache, logits."""
    N, T = X.shape
    emb = params["emb"]          # (256, E)
    W = params["W"]              # (3, E, H)
    U = params["U"]              # (3, H, H)
    b = params["b"]              # (3, H)
    W_out = params["W_out"]      # (H, C)
    b_out = params["b_out"]      # (C,)
    E, H, C = emb.shape[1], W.shape[2], W_out.shape[1]

    # Embedding lookup + dropout
    X_emb = emb[X]               # (N, T, E)
    if train and DROPOUT > 0:
        mask = (rng.random(X_emb.shape) > DROPOUT).astype(np.float32) / (1.0 - DROPOUT)
        X_emb *= mask
    else:
        mask = None

    # GRU forward
    h = np.zeros((N, H), np.float32)
    cache = {"X_emb": X_emb, "mask": mask, "h": [], "z": [], "r": [], "h_tilde": []}
    for t in range(T):
        x_t = X_emb[:, t, :]                 # (N, E)
        z_t = sigmoid(x_t @ W[0] + h @ U[0] + b[0])
        r_t = sigmoid(x_t @ W[1] + h @ U[1] + b[1])
        h_tilde_t = np.tanh(x_t @ W[2] + (r_t * h) @ U[2] + b[2])
        h = (1 - z_t) * h + z_t * h_tilde_t
        cache["h"].append(h.copy())
        cache["z"].append(z_t)
        cache["r"].append(r_t)
        cache["h_tilde"].append(h_tilde_t)
    h_final = h

    # Output
    logits = h_final @ W_out + b_out         # (N, C)
    # Softmax + cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # L2 regularization
    l2 = WD * (np.sum(params["emb"]**2) + np.sum(W**2) + np.sum(U**2) + np.sum(b**2) + np.sum(W_out**2) + np.sum(b_out**2))
    loss += l2

    cache.update({"probs": probs, "h_final": h_final, "logits": logits})
    return loss, cache, logits

def backward(params, cache, X, y):
    N, T = X.shape
    E, H, C = params["emb"].shape[1], params["W"].shape[2], params["W_out"].shape[1]
    probs = cache["probs"]
    h_final = cache["h_final"]
    X_emb = cache["X_emb"]
    mask = cache["mask"]
    h_list = cache["h"]
    z_list = cache["z"]
    r_list = cache["r"]
    h_tilde_list = cache["h_tilde"]

    # Gradients
    grad_emb = np.zeros_like(params["emb"])
    grad_W = np.zeros_like(params["W"])
    grad_U = np.zeros_like(params["U"])
    grad_b = np.zeros_like(params["b"])
    grad_W_out = np.zeros_like(params["W_out"])
    grad_b_out = np.zeros_like(params["b_out"])

    # Output layer gradients
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    grad_W_out = h_final.T @ dlogits + 2 * WD * params["W_out"]
    grad_b_out = dlogits.sum(axis=0) + 2 * WD * params["b_out"]
    dh_next = dlogits @ params["W_out"].T   # (N, H)

    # GRU backward through time
    dh = dh_next
    for t in reversed(range(T)):
        h_t = h_list[t]
        z_t = z_list[t]
        r_t = r_list[t]
        h_tilde_t = h_tilde_t = h_tilde_list[t]
        h_prev = h_list[t-1] if t > 0 else np.zeros((N, H), np.float32)
        x_t = X_emb[:, t, :]

        # dh = dh_next + (1 - z_t) * dh (from h = (1-z)*h_prev + z*h_tilde)
        # Actually, we need to backprop through h = (1-z)*h_prev + z*h_tilde
        # Let's compute gradients for z, h_tilde, h_prev
        dz = (h_tilde_t - h_prev) * dh
        dh_tilde = z_t * dh
        dh_prev = (1 - z_t) * dh

        # Backprop through z_t = sigmoid(x_t W_z + h_prev U_z + b_z)
        dz_pre = dz * dsigmoid(z_t)
        grad_W[0] += x_t.T @ dz_pre + 2 * WD * params["W"][0]
        grad_U[0] += h_prev.T @ dz_pre + 2 * WD * params["U"][0]
        grad_b[0] += dz_pre.sum(axis=0) + 2 * WD * params["b"][0]
        dx_t_z = dz_pre @ params["W"][0].T
        dh_prev += dz_pre @ params["U"][0].T

        # Backprop through r_t = sigmoid(...)
        dr = dh_prev * 0  # r only used in h_tilde, handled below
        # Actually, we need to backprop through h_tilde first
        dh_tilde_pre = dh_tilde * dtanh(h_tilde_t)
        # h_tilde = tanh(x_t W_h + (r_t * h_prev) U_h + b_h)
        grad_W[2] += x_t.T @ dh_tilde_pre + 2 * WD * params["W"][2]
        grad_U[2] += (r_t * h_prev).T @ dh_tilde_pre + 2 * WD * params["U"][2]
        grad_b[2] += dh_tilde_pre.sum(axis=0) + 2 * WD * params["b"][2]
        dx_t_h = dh_tilde_pre @ params["W"][2].T
        d_rh = dh_tilde_pre @ params["U"][2].T  # gradient wrt (r_t * h_prev)

        # Now backprop through r_t * h_prev
        dr += d_rh * h_prev
        dh_prev += d_rh * r_t

        # Backprop through r_t = sigmoid(x_t W_r + h_prev U_r + b_r)
        dr_pre = dr * dsigmoid(r_t)
        grad_W[1] += x_t.T @ dr_pre + 2 * WD * params["W"][1]
        grad_U[1] += h_prev.T @ dr_pre + 2 * WD * params["U"][1]
        grad_b[1] += dr_pre.sum(axis=0) + 2 * WD * params["b"][1]
        dx_t_r = dr_pre @ params["W"][1].T
        dh_prev += dr_pre @ params["U"][1].T

        # Accumulate dx_t
        dx_t = dx_t_z + dx_t_r + dx_t_h
        # Embedding gradient
        if mask is not None:
            dx_t *= mask[:, t, :]
        np.add.at(grad_emb, X[:, t], dx_t)

        dh = dh_prev  # for next iteration (previous time step)

    return {"emb": grad_emb, "W": grad_W, "U": grad_U, "b": grad_b, "W_out": grad_W_out, "b_out": grad_b_out}

def adam_step(params, grads, state, t, lr=LR):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for key in params:
        g = grads[key]
        m, v = state[key]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        state[key] = (m, v)

def accuracy(params, X, y):
    _, _, logits = forward(params, X, y, train=False)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def save_weights(params, path, d=16, classes=65):
    magic = 0x47525531  # 'GRU1'
    emb_dim = params["emb"].shape[1]
    hidden = params["W"].shape[2]
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", magic, d, emb_dim, hidden, classes))
        f.write(params["emb"].astype("<f4").tobytes())
        f.write(params["W"].astype("<f4").tobytes())
        f.write(params["U"].astype("<f4").tobytes())
        f.write(params["b"].astype("<f4").tobytes())
        f.write(params["W_out"].astype("<f4").tobytes())
        f.write(params["b_out"].astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    classes = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # Split for validation (last 20%)
    split = N * 4 // 5
    idx = np.arange(N)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    params = init_params(rng, classes=classes)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    best_val = 0.0
    best_params = None
    best_epoch = 0

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            batch_idx = order[s:s+BATCH]
            xb, yb = X_train[batch_idx], y_train[batch_idx]
            t += 1
            loss, cache, _ = forward(params, xb, yb, train=True, rng=rng)
            grads = backward(params, cache, xb, yb)
            adam_step(params, grads, state, t)
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch + 1
            best_params = {k: v.copy() for k, v in params.items()}
        print(f"epoch {epoch+1}: val_acc={val_acc:.4f}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    if best_params is not None:
        params = best_params
        state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(N)
            for s in range(0, N, BATCH):
                batch_idx = order[s:s+BATCH]
                xb, yb = X[batch_idx], y[batch_idx]
                t += 1
                loss, cache, _ = forward(params, xb, yb, train=True, rng=rng)
                grads = backward(params, cache, xb, yb)
                adam_step(params, grads, state, t)

    save_weights(params, sys.argv[4], d=d, classes=classes)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *emb = p; p += 256 * E;
    float *W = p; p += 3 * E * H;
    float *U = p; p += 3 * H * H;
    float *b = p; p += 3 * H;
    float *W_out = p; p += H * C;
    float *b_out = p; p += C;
    if ((char *)p != (char *)wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            // z = sigmoid(e W_z + h U_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U[k2 * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(e W_r + h U_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b[H + j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W[E * H + k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U[H * H + k2 * H + j];
                r[j] = sigmoidf(sum);
            }
            // h_tilde = tanh(e W_h + (r*h) U_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b[2*H + j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W[2*E*H + k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * U[2*H*H + k2 * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // logits = h W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```