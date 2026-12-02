```hypothesis
Family: label-embed (shared byte embeddings + linear classifier). The 16-byte context consists of categorical bytes; a linear model on one-hot per position (4096 features) ignores similarities between characters. Learning a shared 256×D embedding matrix (D=8) and a linear layer on the concatenated embeddings (16×D=128 features) drastically reduces parameters (10k vs 266k), captures character-level regularities, and should generalize better on the small 24k training set. Inference is a few hundred FLOPs per item. If dev accuracy ≤ 0.3375 (label-linear) the hypothesis fails.
```

```python
"""label-embed: shared byte embeddings + linear classifier for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameter D (embedding dim) chosen on last 20% of train (tuning split), then retrain on all train.
Weights format: magic 0x454D4244, d, D, C; float32 E[256][D], W[d*D][C], b[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
BATCH = 64
EPOCHS = 50
L2 = 1e-5
D_CANDIDATES = [4, 8, 16, 32]  # embedding dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_va, y_va, D, C, rng):
    n, d = X_tr.shape
    # init
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W = (rng.normal(0, 0.01, (d * D, C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            # forward
            emb = E[xb]                     # (B, d, D)
            flat = emb.reshape(len(yb), -1)  # (B, d*D)
            logits = flat @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            grad_out = probs
            grad_out[np.arange(len(yb)), yb] -= 1.0
            grad_out /= len(yb)
            grad_W = flat.T @ grad_out + L2 * W
            grad_b = grad_out.sum(0)
            # backprop to embeddings
            grad_flat = grad_out @ W.T
            grad_emb = grad_flat.reshape(len(yb), d, D)
            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb, grad_emb)
            grad_E += L2 * E
            grads = [grad_E, grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    emb_va = E[X_va].reshape(len(y_va), -1)
    logits_va = emb_va @ W + b
    pred = logits_va.argmax(axis=1)
    return (pred == y_va).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = len(y)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_D, best_acc, best_params = None, -1.0, None
    for D in D_CANDIDATES:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, D, C, np.random.default_rng(SEED))
        if acc > best_acc:
            best_acc, best_D, best_params = acc, D, params

    # retrain on all data with best_D
    rng2 = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X[:1], y[:1], best_D, C, rng2)  # dummy validation
    E, W, b = final_params

    # pack weights
    magic = 0x454D4244  # "EMBD"
    out = struct.pack("<4i", magic, d, best_D, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64).
 * Weights format: magic 0x454D4244, d, D, C; float32 E[256][D], W[d*D][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (256L * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + 256L * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * D;
            memcpy(emb + j * D, e, D * sizeof(float));
        }

        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < d * D; f++) {
            float v = emb[f];
            if (v == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += v * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```