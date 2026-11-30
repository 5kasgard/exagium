```hypothesis
Family: label-emb-mlp (per-position byte embeddings + one hidden ReLU layer).
Why: The 16-byte context has strong positional patterns; factorizing the large one-hot linear model (16×256×65) into embeddings (16×256×E) and a small MLP (E×H + H×65) reduces parameters, improves generalization on the small Tinyshakespeare dataset, and keeps inference fast (≈16E + EH + H×65 FLOPs). Embedding size E and hidden size H are tuned on the last 20% of train.in.
Failure: Dev accuracy ≤ 0.3375 (label-linear) or instructions/item ≥ 7359 (label-linear).
```

```python
"""label-emb-mlp: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Hyperparameters (E, H, lr, epochs) chosen on
last 20% of train.in (file order), then final model trained on all train.in.
Weights format: magic 0x454D424C, d, E, H, C (int32); embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = {
    'E': [8, 16],
    'H': [32, 64],
    'lr': [1e-3, 3e-3],
    'epochs': [20, 40],
}
BATCH = 64
L2 = 1e-5
SAMPLES = 600000  # max samples per epoch for epoch count


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, E, H, C):
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        Xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        # embed
        z = np.zeros((len(Xb), d*E), np.float32)
        for j in range(d):
            z[:, j*E:(j+1)*E] = emb[j, Xb[:, j]]
        # hidden
        h = z @ W1 + b1
        h = np.maximum(h, 0)
        # output
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X_tr, y_tr, X_val, y_val, d, C, E, H, lr, epochs, rng):
    # init
    emb = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
    W1 = rng.uniform(-0.1, 0.1, (d*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            # forward
            z = np.zeros((len(xb), d*E), np.float32)
            for j in range(d):
                z[:, j*E:(j+1)*E] = emb[j, xb[:, j]]
            h = z @ W1 + b1
            relu = h > 0
            h_relu = h * relu
            logits = h_relu @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            gW2 = h_relu.T @ probs
            gb2 = probs.sum(axis=0)
            gh_relu = probs @ W2.T
            gh = gh_relu * relu
            gW1 = z.T @ gh
            gb1 = gh.sum(axis=0)
            # embedding gradients
            gemb = np.zeros_like(emb)
            for j in range(d):
                gj = gh[:, j*E:(j+1)*E]
                for b in range(256):
                    mask = (xb[:, j] == b)
                    if mask.any():
                        gemb[j, b] = gj[mask].sum(axis=0)
            # L2
            gW1 += L2 * W1
            gW2 += L2 * W2
            gemb += L2 * emb
            grads = [gemb, gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    tr_size = n - val_size
    X_tr, X_val = X[:tr_size], X[tr_size:]
    y_tr, y_val = y[:tr_size], y[tr_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_hp = None
    # grid search
    for E in GRID['E']:
        for H in GRID['H']:
            for lr in GRID['lr']:
                for epochs in GRID['epochs']:
                    hp_rng = np.random.default_rng(SEED + hash((E,H,lr,epochs)) % 2**32)
                    params = train_model(X_tr, y_tr, X_val, y_val, d, C, E, H, lr, epochs, hp_rng)
                    acc = accuracy(params, X_val, y_val, d, E, H, C)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = params
                        best_hp = (E, H, lr, epochs)
    print(f"Best hyperparams: E={best_hp[0]}, H={best_hp[1]}, lr={best_hp[2]}, epochs={best_hp[3]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparams
    E, H, lr, epochs = best_hp
    final_rng = np.random.default_rng(SEED + 12345)
    final_params = train_model(X, y, X_val, y_val, d, C, E, H, lr, epochs, final_rng)
    emb, W1, b1, W2, b2 = final_params

    # write weights
    magic = 0x454D424C  # 'EMBL'
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte (class index).
 * Weights format: magic 0x454D424C, d, E, H, C (int32);
 * embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (float32, little-endian). */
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
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    if (!z || !h || !logits) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed
        for (int j = 0; j < d * E; j++) z[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int ee = 0; ee < E; ee++) z[j * E + ee] = e[ee];
        }
        // hidden layer: h = ReLU(z @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += z[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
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