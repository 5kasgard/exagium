```hypothesis
Family: label-emblinear (byte embeddings + linear classifier). Learns dense embeddings for each byte value, concatenates across 16 positions, and applies a linear layer to predict next character. Embeddings capture semantic similarity between characters (e.g., letters cluster), improving generalization over one-hot linear models and potentially beating Kneser-Ney (0.5157) with far fewer parameters and lower inference cost. Failure if dev accuracy ≤ 0.5157 or inference cost exceeds label-linear (7359 Ir/item).
```

```python
import json, math, struct, sys
import numpy as np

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

def train_eval(X_tr, y_tr, X_te, y_te, d, C, E, lr, l2, epochs, rng):
    # Embedding matrix: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Weight matrix: (d*E) x C
    W = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # Embedding lookup and concat
            emb_seq = emb[xb]  # (B, d, E)
            flat = emb_seq.reshape(len(yb), -1)  # (B, d*E)
            logits = flat @ W + b
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # Gradients
            grad_W = flat.T @ probs + l2 * W
            grad_b = probs.sum(axis=0)
            # Embedding gradient: backprop through concat
            grad_flat = probs @ W.T  # (B, d*E)
            grad_emb_seq = grad_flat.reshape(len(yb), d, E)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_emb_seq)
            grad_emb += l2 * emb
            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Evaluate
    emb_seq = emb[X_te]
    flat = emb_seq.reshape(X_te.shape[0], -1)
    logits = flat @ W + b
    preds = logits.argmax(axis=1)
    acc = (preds == y_te).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    # Hyperparameter grid
    best_acc, best_params, best_cfg = -1, None, None
    for E in (16, 32, 64):
        for lr in (0.01, 0.03):
            for epochs in (5, 10, 20):
                acc, params = train_eval(X_tr, y_tr, X_te, y_te, d, C, E, lr, 1e-4, epochs, rng)
                if acc > best_acc:
                    best_acc, best_params, best_cfg = acc, params, (E, lr, epochs)
    print(f"Best config: E={best_cfg[0]}, lr={best_cfg[1]}, epochs={best_cfg[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X[:1], y[:1], d, C, best_cfg[0], best_cfg[1], 1e-4, best_cfg[2], rng)
    emb, W, b = final_params
    # Write weights: magic, d, E, C, emb (256*E), W (d*E*C), b (C)
    E = best_cfg[0]
    magic = 0x454D424C  # "LMBE" in little-endian
    header = struct.pack("<4i", magic, d, E, C)
    out = header + emb.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (256L * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + 256L * E;
    const float *b = W + (long)d * E * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Build concatenated embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }
        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int idx = 0; idx < d * E; idx++) {
            float v = concat[idx];
            if (v != 0.0f) {
                const float *w = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += v * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```