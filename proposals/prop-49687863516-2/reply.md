```hypothesis
We propose label-emb-mlp: a model with per-feature embeddings (size E) that are summed and fed to an optional ReLU hidden layer (size H) then a linear output. This captures feature interactions better than linear models while staying fast at inference. Hyperparameters (E, H, lr) are chosen on the last 20% of train.in, then retrained on all data. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds ~1000 Ir/item, the family is not competitive.
```

```python
"""label-emb-mlp: per-feature embeddings summed -> optional ReLU -> linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x454D424C, d, E, H, C; float32 embed[d*256*E], then if H: W1[E*H], b1[H], W2[H*C], b2[C] else W2[E*C], b2[C].
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3]
E_GRID = [8, 16]
H_GRID = [0, 16, 32]
L2 = 1e-4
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


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def train_eval(X_tr, y_tr, X_va, y_va, d, C, E, H, lr, rng):
    n_tr = X_tr.shape[0]
    # embeddings: (d*256, E)
    emb = (rng.uniform(-1, 1, (d * 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W2 = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W2, b2]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X, params):
        # X: (n, d) uint8
        n = X.shape[0]
        # sum embeddings
        # we can do: for each feature j, add emb[j*256 + X[:,j]]
        # vectorized: create indices (n, d) -> (n*d,) and use advanced indexing? but we need sum per sample.
        # Since d=14 small, we loop over features.
        h = np.zeros((n, params[0].shape[1]), dtype=np.float32)  # (n, E)
        emb = params[0]
        for j in range(d):
            h += emb[j * 256 + X[:, j]]
        if H:
            W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
            a = h @ W1 + b1
            h_relu = np.maximum(a, 0)
            logits = h_relu @ W2 + b2
            return logits, h, a, h_relu
        else:
            W2, b2 = params[1], params[2]
            logits = h @ W2 + b2
            return logits, h, None, None

    def softmax_grad(logits, y):
        # logits (n, C)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (n, C)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, h, a, h_relu = forward(xb, params)
            g = softmax_grad(logits, yb)  # (batch, C)

            if H:
                emb, W1, b1, W2, b2 = params
                # grad for W2, b2
                grad_W2 = h_relu.T @ g + L2 * W2
                grad_b2 = g.sum(axis=0)
                # grad for h_relu
                gh_relu = g @ W2.T
                # grad for a (ReLU)
                ga = gh_relu * (a > 0)
                # grad for W1, b1
                grad_W1 = h.T @ ga + L2 * W1
                grad_b1 = ga.sum(axis=0)
                # grad for h (embedding sum)
                gh = ga @ W1.T  # (batch, E)
                # grad for embeddings
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    idx_emb = j * 256 + xb[:, j]
                    np.add.at(grad_emb, idx_emb, gh)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                emb, W2, b2 = params
                grad_W2 = h.T @ g + L2 * W2
                grad_b2 = g.sum(axis=0)
                gh = g @ W2.T  # (batch, E)
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    idx_emb = j * 256 + xb[:, j]
                    np.add.at(grad_emb, idx_emb, gh)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # validation accuracy
    logits_va, _, _, _ = forward(X_va, params)
    y_pred = logits_va.argmax(axis=1)
    return accuracy(y_va, y_pred), params


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_all.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_va, y_va = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_cfg = None

    for E in E_GRID:
        for H in H_GRID:
            for lr in LR_GRID:
                # deterministic sub-seed per config
                sub_rng = np.random.default_rng(SEED + hash((E, H, lr)) % 2**32)
                acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, C, E, H, lr, sub_rng)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_cfg = (E, H, lr)
                print(f"E={E} H={H} lr={lr} val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best config: E={best_cfg[0]} H={best_cfg[1]} lr={best_cfg[2]} val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best config
    E, H, lr = best_cfg
    rng = np.random.default_rng(SEED)
    # We need to retrain from scratch on all data. Use same initialization scheme but new seed?
    # To be deterministic, we can just continue training from best_params? But best_params were trained on subset.
    # The contract says: choose settings on tuning split, then train on all of train.
    # So we should retrain from scratch on all data with the chosen hyperparameters.
    # We'll use a fixed seed for final training (e.g., SEED+999) to be deterministic.
    final_rng = np.random.default_rng(SEED + 999)
    _, final_params = train_eval(X_all, y_all, X_all[:1], y_all[:1], d, C, E, H, lr, final_rng)
    # Note: train_eval returns params after training; we ignore the validation accuracy (we pass dummy validation).

    # Save weights
    magic = 0x454D424C  # 'LBME'
    out = struct.pack("<5i", magic, d, best_cfg[0], best_cfg[1], C)
    emb = final_params[0]
    out += emb.astype("<f4").tobytes()
    if H:
        W1, b1, W2, b2 = final_params[1], final_params[2], final_params[3], final_params[4]
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        W2, b2 = final_params[1], final_params[2]
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index.
 * Weights format: magic 0x454D424C, d, E, H, C; float32 emb[d*256*E]; if H: W1[E*H], b1[H], W2[H*C], b2[C] else W2[E*C], b2[C].
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (C < 1 || C > 256 || d < 1 || E < 1 || H < 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long emb_size = (long)d * 256 * E;
    long expected;
    if (H) {
        expected = 20 + 4L * (emb_size + E * H + H + H * C + C);
    } else {
        expected = 20 + 4L * (emb_size + E * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_size;
    const float *b1 = W1 + (H ? (long)E * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (long)H * C : (long)E * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * (H ? H : E));
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum embeddings
        if (H) {
            for (int u = 0; u < E; u++) h[u] = 0.0f;
        } else {
            for (int c = 0; c < C; c++) scores[c] = b2[c];
        }
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            if (H) {
                for (int u = 0; u < E; u++) h[u] += e[u];
            } else {
                for (int c = 0; c < C; c++) {
                    float sum = 0.0f;
                    for (int u = 0; u < E; u++) sum += e[u] * W2[u * C + c];
                    scores[c] += sum;
                }
            }
        }

        if (H) {
            // hidden layer
            for (int u = 0; u < H; u++) {
                float val = b1[u];
                for (int e = 0; e < E; e++) val += h[e] * W1[e * H + u];
                h[u] = val > 0.0f ? val : 0.0f;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float val = b2[c];
                for (int u = 0; u < H; u++) val += h[u] * W2[u * C + c];
                scores[c] = val;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```