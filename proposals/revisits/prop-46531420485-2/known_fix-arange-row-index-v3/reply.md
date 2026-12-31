```hypothesis
Family: label-embmlp (positional embedding + one-hidden-layer MLP).
Why: The 16-byte context benefits from learned per-position embeddings that capture byte statistics, followed by a non-linear hidden layer to model interactions between positions. This is more expressive than the linear model (which is a rank-limited special case) and faster than GBDT. The embedding lookup is cheap, and the hidden layer can be sized for a good accuracy/cost trade-off.
Failure signal: If validation accuracy on the tuning split (last 20% of train) does not exceed label-linear's 0.3375, the family does not justify its extra cost.
```

```python
"""label-embmlp: positional embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Tunes E, H, lr on last 20% of train, then retrains on all train."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid to try on the tuning split
GRID = [
    {"E": 16, "H": 64,  "lr": 3e-3, "batch": 64, "epochs": 15},
    {"E": 32, "H": 128, "lr": 3e-3, "batch": 64, "epochs": 15},
    {"E": 64, "H": 256, "lr": 2e-3, "batch": 64, "epochs": 15},
]
SEED = 1
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, E, H, C, rng):
    # embeddings: (d, 256, E)
    emb = rng.normal(0, 1.0 / math.sqrt(E), size=(d, 256, E)).astype(np.float32)
    # hidden layer: (H, d*E)
    W_hid = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(H, d * E)).astype(np.float32)
    b_hid = np.zeros(H, np.float32)
    # output layer: (C, H)
    W_out = rng.normal(0, 1.0 / math.sqrt(H), size=(C, H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    return {"emb": emb, "W_hid": W_hid, "b_hid": b_hid, "W_out": W_out, "b_out": b_out}


def forward(X, params):
    """X: (n, d) uint8. Returns logits (n, C), hidden (n, H), concat_emb (n, d*E)."""
    n, d = X.shape
    E = params["emb"].shape[2]
    H = params["W_hid"].shape[0]
    C = params["W_out"].shape[0]
    # gather embeddings
    # emb shape (d, 256, E), X shape (n, d) -> (n, d, E)
    concat = params["emb"][np.arange(d), X.T].transpose(1, 0, 2).reshape(n, d * E)
    # hidden layer
    hid_pre = concat @ params["W_hid"].T + params["b_hid"]  # (n, H)
    hid = np.maximum(hid_pre, 0)
    # output layer
    logits = hid @ params["W_out"].T + params["b_out"]  # (n, C)
    return logits, hid, concat


def loss_and_grad(X, y, params, l2):
    n = X.shape[0]
    logits, hid, concat = forward(X, params)
    # softmax + cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    log_lik = -np.log(probs[np.arange(n), y] + 1e-12)
    loss = log_lik.mean()
    # L2 regularization
    for key in ["W_hid", "W_out", "emb"]:
        loss += 0.5 * l2 * np.sum(params[key] ** 2)
    # gradients
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # output layer
    dW_out = dlogits.T @ hid + l2 * params["W_out"]
    db_out = dlogits.sum(axis=0)
    # hidden layer
    dhid = dlogits @ params["W_out"]
    dhid_pre = dhid * (hid > 0)
    # hidden weights
    dW_hid = dhid_pre.T @ concat + l2 * params["W_hid"]
    db_hid = dhid_pre.sum(axis=0)
    # embeddings
    dconcat = dhid_pre @ params["W_hid"]  # (n, d*E)
    dconcat = dconcat.reshape(n, X.shape[1], -1)  # (n, d, E)
    demb = np.zeros_like(params["emb"])
    for j in range(X.shape[1]):
        np.add.at(demb[j], X[:, j], dconcat[:, j])
    demb += l2 * params["emb"]
    grads = {"emb": demb, "W_hid": dW_hid, "b_hid": db_hid,
             "W_out": dW_out, "b_out": db_out}
    return loss, grads


def adam_step(params, grads, state, t, lr):
    for key in params:
        g = grads[key]
        m, v = state[key]
        m *= BETA1; m += (1 - BETA1) * g
        v *= BETA2; v += (1 - BETA2) * g * g
        m_hat = m / (1 - BETA1 ** t)
        v_hat = v / (1 - BETA2 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + EPS)
        state[key] = (m, v)


def train_model(X, y, config, seed, epochs):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    C = 65
    E, H = config["E"], config["H"]
    params = init_params(d, E, H, C, rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    n = X.shape[0]
    batch = config["batch"]
    lr = config["lr"]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            _, grads = loss_and_grad(Xb, yb, params, L2)
            t += 1
            adam_step(params, grads, state, t, lr)
    return params


def evaluate(X, y, params):
    logits, _, _ = forward(X, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def save_weights(params, d, E, H, C, path):
    # magic: 0x454D424D ('EMBM')
    magic = 0x454D424D
    header = struct.pack("<5i", magic, d, E, H, C)
    # order: emb (d,256,E), W_hid (H, d*E), b_hid (H), W_out (C, H), b_out (C)
    emb = params["emb"].astype("<f4").tobytes()
    W_hid = params["W_hid"].astype("<f4").tobytes()
    b_hid = params["b_hid"].astype("<f4").tobytes()
    W_out = params["W_out"].astype("<f4").tobytes()
    b_out = params["b_out"].astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(header + emb + W_hid + b_hid + W_out + b_out)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # split: last 20% for tuning
    n_val = n // 5
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    best_acc = -1.0
    best_cfg = None
    best_params = None
    for cfg in GRID:
        # train on train split with fixed seed for reproducibility
        params = train_model(X_train, y_train, cfg, SEED, cfg["epochs"])
        acc = evaluate(X_val, y_val, params)
        print(f"Config {cfg} -> val acc {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    print(f"Best config: {best_cfg} with val acc {best_acc:.4f}", file=sys.stderr)
    # retrain on full data with best config (more epochs)
    final_epochs = best_cfg["epochs"] * 2
    final_params = train_model(X, y, best_cfg, SEED, final_epochs)
    save_weights(final_params, d, best_cfg["E"], best_cfg["H"], C, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E          // emb
        + 4L * H * d * E            // W_hid
        + 4L * H                    // b_hid
        + 4L * C * H                // W_out
        + 4L * C;                   // b_out
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *emb = (float *)(wb + 20);
    float *W_hid = emb + d * 256 * E;
    float *b_hid = W_hid + H * d * E;
    float *W_out = b_hid + H;
    float *b_out = W_out + C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + (j * 256 + xi[j]) * E;
            float *dst = concat + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // hidden layer: relu(W_hid * concat + b_hid)
        for (int h = 0; h < H; h++) {
            float acc = b_hid[h];
            const float *row = W_hid + h * d * E;
            for (int idx = 0; idx < d * E; idx++) acc += concat[idx] * row[idx];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // output layer: W_out * hidden + b_out
        for (int c = 0; c < C; c++) {
            float acc = b_out[c];
            const float *row = W_out + c * H;
            for (int h = 0; h < H; h++) acc += hidden[h] * row[h];
            scores[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```