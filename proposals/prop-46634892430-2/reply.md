```hypothesis
Family: label-embmlp (shared token embeddings + positional embeddings + one ReLU hidden layer).
Why: The 16-byte context has strong positional patterns; shared embeddings reduce parameters vs. one-hot linear while capturing
     cross-position interactions via the hidden layer. This should exceed label-linear accuracy (0.3375) with similar inference cost.
Failure: If dev accuracy ≤ 0.3475 or inference instructions/item > 15000 (2× label-linear), the hypothesis fails.
```

```python
"""label-embmlp: shared token embeddings, positional embeddings, one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen via tuning on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000
E = 32        # embedding dimension
H = 64        # hidden layer size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning (file order)
    tune_sz = n // 5
    train_idx = np.arange(n - tune_sz)
    tune_idx  = np.arange(n - tune_sz, n)

    # Hyperparameter grid (E, H, lr, epochs_for_tuning)
    grid = [
        (32, 64, 3e-3, 10),
        (32, 128, 3e-3, 10),
        (64, 64, 1e-3, 10),
        (16, 64, 3e-3, 10),
    ]
    best_acc = -1.0
    best_cfg = None
    best_params = None

    for cfg in grid:
        E_cfg, H_cfg, lr_cfg, tune_epochs = cfg
        rng = np.random.default_rng(SEED + hash(cfg) % 1000)
        # Initialize parameters
        token_emb = (rng.uniform(-1, 1, (256, E_cfg)) * math.sqrt(6.0 / 256)).astype(np.float32)
        pos_emb   = (rng.uniform(-1, 1, (d, E_cfg)) * math.sqrt(6.0 / d)).astype(np.float32)
        W1 = (rng.uniform(-1, 1, (d * E_cfg, H_cfg)) * math.sqrt(6.0 / (d * E_cfg))).astype(np.float32)
        b1 = np.zeros(H_cfg, np.float32)
        W2 = (rng.uniform(-1, 1, (H_cfg, C)) * math.sqrt(6.0 / H_cfg)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [token_emb, pos_emb, W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        def forward(Xb):
            # Xb: (batch, d)
            batch = Xb.shape[0]
            tok = token_emb[Xb]                     # (batch, d, E)
            emb = tok + pos_emb[None, :, :]         # (batch, d, E)
            flat = emb.reshape(batch, d * E_cfg)
            hidden_pre = flat @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)
            logits = hidden @ W2 + b2
            return logits, hidden, hidden_pre, flat

        def loss_grad(logits, yb):
            batch = logits.shape[0]
            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch), yb] -= 1.0
            dlogits = probs / batch
            return dlogits

        # Tuning training
        for _ in range(tune_epochs):
            order = rng.permutation(len(train_idx))
            for s in range(0, len(train_idx), BATCH):
                idx = train_idx[order[s:s+BATCH]]
                Xb, yb = X[idx], y[idx]
                logits, hidden, hidden_pre, flat = forward(Xb)
                dlogits = loss_grad(logits, yb)
                # Backprop
                dW2 = hidden.T @ dlogits + L2 * W2
                db2 = dlogits.sum(0)
                dhidden = dlogits @ W2.T
                dhidden[hidden_pre <= 0] = 0
                dW1 = flat.T @ dhidden + L2 * W1
                db1 = dhidden.sum(0)
                dflat = dhidden @ W1.T
                demb = dflat.reshape(Xb.shape[0], d, E_cfg)
                dtoken_emb = np.zeros_like(token_emb)
                # accumulate gradients for token embeddings
                for j in range(d):
                    np.add.at(dtoken_emb, Xb[:, j], demb[:, j, :])
                dpos_emb = demb.sum(axis=0)
                grads = [dtoken_emb, dpos_emb, dW1, db1, dW2, db2]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= lr_cfg * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Evaluate on tuning set
        logits, _, _, _ = forward(X[tune_idx])
        pred = logits.argmax(axis=1)
        acc = (pred == y[tune_idx]).mean()
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = [p.copy() for p in params]

    print(f"Best config: E={best_cfg[0]}, H={best_cfg[1]}, lr={best_cfg[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    E_best, H_best, lr_best, _ = best_cfg
    token_emb, pos_emb, W1, b1, W2, b2 = best_params
    params = [token_emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    total_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward_all(Xb):
        batch = Xb.shape[0]
        tok = token_emb[Xb]
        emb = tok + pos_emb[None, :, :]
        flat = emb.reshape(batch, d * E_best)
        hidden_pre = flat @ W1 + b1
        hidden = np.maximum(hidden_pre, 0)
        logits = hidden @ W2 + b2
        return logits, hidden, hidden_pre, flat

    for _ in range(total_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, hidden, hidden_pre, flat = forward_all(Xb)
            dlogits = loss_grad(logits, yb)
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(0)
            dhidden = dlogits @ W2.T
            dhidden[hidden_pre <= 0] = 0
            dW1 = flat.T @ dhidden + L2 * W1
            db1 = dhidden.sum(0)
            dflat = dhidden @ W1.T
            demb = dflat.reshape(Xb.shape[0], d, E_best)
            dtoken_emb = np.zeros_like(token_emb)
            for j in range(d):
                np.add.at(dtoken_emb, Xb[:, j], demb[:, j, :])
            dpos_emb = demb.sum(axis=0)
            grads = [dtoken_emb, dpos_emb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr_best * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, E, H, C, then arrays in order (row-major float32)
    magic = 0x454D424C  # "L B M E" little-endian
    out = struct.pack("<5i", magic, d, E_best, H_best, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E < 1 || H < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20 + 4L * (256L * E + d * E + d * E * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *token_emb = (const float *)(hd + 5);
    const float *pos_emb   = token_emb + 256L * E;
    const float *W1        = pos_emb   + d * E;
    const float *b1        = W1        + (long)d * E * H;
    const float *W2        = b1        + H;
    const float *b2        = W2        + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concat = token_emb[xi[j]] + pos_emb[j] for j=0..15
        for (int j = 0; j < d; j++) {
            const float *tok = token_emb + (long)xi[j] * E;
            const float *ps  = pos_emb   + (long)j * E;
            float *dst = concat + (long)j * E;
            for (int e = 0; e < E; e++) dst[e] = tok[e] + ps[e];
        }

        // hidden = ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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