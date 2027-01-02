```hypothesis
We propose a positional embedding MLP (posemb-mlp) that shares a character embedding matrix across all 16 positions and adds learned positional embeddings. The summed embedding vector is fed to a one-hidden-layer ReLU MLP. This captures n-gram statistics via distributed representations while preserving order, and generalizes across similar contexts better than Kneser-Ney. Hyperparameters are chosen on the last 20% of train.in. Failure would manifest as overfitting on the small training set or insufficient embedding capacity.
```

```python
import json, math, struct, sys

import numpy as np

# Grid search space
GRID = {
    'D': [32, 64],
    'H': [64, 128],
    'LR': [1e-3, 3e-3],
    'L2': [1e-4, 1e-5],
}
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, X_val, y_val, D, H, LR, L2, epochs, rng):
    n, d = X.shape
    C = 65
    # Initialize weights
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    P = (rng.uniform(-1, 1, (d, D)) * math.sqrt(6.0 / d)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [E, P, W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [E, P, W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # Embedding lookup and sum
        # We'll do it by accumulating over positions
        x = np.zeros((batch, D), dtype=np.float32)
        for pos in range(d):
            x += E[Xb[:, pos]] + P[pos]
        if H:
            h = x @ W1 + b1
            h = np.maximum(h, 0)
            logits = h @ W2 + b2
        else:
            logits = x @ W1 + b1
        return logits, x if H else None

    def softmax_grad(logits, yb):
        # logits: (batch, C), yb: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h = forward(Xb)
            g = softmax_grad(logits, yb)
            if H:
                # g: (batch, C)
                grad_W2 = h.T @ g + L2 * W2
                grad_b2 = g.sum(0)
                gh = g @ W2.T
                gh[h <= 0] = 0
                grad_W1 = x.T @ gh + L2 * W1
                grad_b1 = gh.sum(0)
                # Embedding gradients
                grad_E = np.zeros_like(E)
                grad_P = np.zeros_like(P)
                for pos in range(d):
                    # x = sum(E[Xb[:,pos]] + P[pos])
                    # dx/dE = 1 for each example's byte
                    np.add.at(grad_E, Xb[:, pos], gh)
                    grad_P[pos] += gh.sum(0)
                grad_E += L2 * E
                grad_P += L2 * P
                grads = [grad_E, grad_P, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = x.T @ g + L2 * W1
                grad_b1 = g.sum(0)
                grad_E = np.zeros_like(E)
                grad_P = np.zeros_like(P)
                for pos in range(d):
                    np.add.at(grad_E, Xb[:, pos], g)
                    grad_P[pos] += g.sum(0)
                grad_E += L2 * E
                grad_P += L2 * P
                grads = [grad_E, grad_P, grad_W1, grad_b1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Evaluate on validation
    logits_val, _ = forward(X_val)
    preds = logits_val.argmax(axis=1)
    acc = (preds == y_val).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = n - n // 5
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_cfg = None

    for D in GRID['D']:
        for H in GRID['H']:
            for LR in GRID['LR']:
                for L2 in GRID['L2']:
                    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
                    acc, params = train_model(X_train, y_train, X_val, y_val, D, H, LR, L2, epochs, rng)
                    print(f"D={D} H={H} LR={LR} L2={L2} acc={acc:.4f}", file=sys.stderr)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = params
                        best_cfg = (D, H, LR, L2)

    print(f"Best config: D={best_cfg[0]} H={best_cfg[1]} LR={best_cfg[2]} L2={best_cfg[3]} acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    D, H, LR, L2 = best_cfg
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    _, final_params = train_model(X, y, X_val[:1], y_val[:1], D, H, LR, L2, epochs, rng)

    # Save weights
    # Magic: 0x50454D4C ("PEML")
    # d, D, H, C
    d = X.shape[1]
    C = 65
    E, P, W1, b1 = final_params[0], final_params[1], final_params[2], final_params[3]
    out = struct.pack("<5i", 0x50454D4C, d, D, H, C)
    out += E.astype("<f4").tobytes()
    out += P.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2, b2 = final_params[4], final_params[5]
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x50454D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (256L * D + (long)d * D + (long)D * (H ? H : C) + (H ? H : C) + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *P = E + 256L * D;
    const float *W1 = P + (long)d * D;
    const float *b1 = W1 + (long)D * (H ? H : C);
    const float *W2 = H ? b1 + (H ? H : C) : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < D; j++) emb_sum[j] = 0.0f;
        for (int pos_i = 0; pos_i < d; pos_i++) {
            const float *e = E + (long)xi[pos_i] * D;
            const float *p = P + (long)pos_i * D;
            for (int j = 0; j < D; j++) emb_sum[j] += e[j] + p[j];
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < D; j++) sum += emb_sum[j] * W1[(long)j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < D; j++) sum += emb_sum[j] * W1[(long)j * C + c];
                logits[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```