```hypothesis
Family: label-emb (embedding + linear). Each of the 14 byte features gets a learned dense vector of size E; concatenated embeddings feed a linear classifier. This captures categorical interactions better than one-hot linear while staying far smaller and faster than label-mlp16. Tuning E on the last 20% of train.in should yield a sweet spot. If dev accuracy does not exceed 0.8524 (label-linear) the approach is not suitable for this task.
```
```python
"""label-emb: embedding + linear for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes each of the 14 features as a learned embedding of size E (tuned on last 20% of train),
concatenates them, and applies a linear layer to 2 classes. Trained with Adam + cross-entropy.
Weights format: magic 0x454D4244, int32 d, E, C; float32 emb[d][256][E], W[C][d*E], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-2, 1e-4, 64, 50
E_CANDIDATES = [2, 4, 8, 16]   # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()

def train_eval(X_tr, y_tr, X_va, y_va, d, C, E, rng):
    # parameters
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W = (rng.normal(0, 0.01, (C, d * E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward: concatenate embeddings
            cat = np.concatenate([emb[j, xb[:, j]] for j in range(d)], axis=1)  # (B, d*E)
            logits = cat @ W.T + b
            # softmax + cross-entropy gradient
            logits -= logits.max(1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # gradients
            gW = probs.T @ cat + L2 * W
            gb = probs.sum(0)
            # embedding gradients: scatter-add
            gemb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(gemb[j], xb[:, j], probs @ W[:, j*E:(j+1)*E])
            gemb += L2 * emb
            grads = [gemb, gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    cat_va = np.concatenate([emb[j, X_va[:, j]] for j in range(d)], axis=1)
    logits_va = cat_va @ W.T + b
    return accuracy(logits_va, y_va), params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_E, best_acc, best_params = None, -1.0, None
    for E in E_CANDIDATES:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, C, E, rng)
        if acc > best_acc:
            best_acc, best_E, best_params = acc, E, params
    # retrain on all data with best_E
    _, best_params = train_eval(X, y, X[:1], y[:1], d, C, best_E, rng)  # dummy val, but we need fresh rng state
    # actually retrain properly on all data
    emb, W, b = best_params
    rng = np.random.default_rng(SEED)
    # re-initialize and train on full data
    emb = (rng.normal(0, 0.01, (d, 256, best_E))).astype(np.float32)
    W = (rng.normal(0, 0.01, (C, d * best_E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            cat = np.concatenate([emb[j, xb[:, j]] for j in range(d)], axis=1)
            logits = cat @ W.T + b
            logits -= logits.max(1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            gW = probs.T @ cat + L2 * W
            gb = probs.sum(0)
            gemb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(gemb[j], xb[:, j], probs @ W[:, j*best_E:(j+1)*best_E])
            gemb += L2 * emb
            grads = [gemb, gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    emb, W, b = params
    # write weights.bin
    magic = 0x454D4244  # 'EMBD'
    out = struct.pack("<4i", magic, d, best_E, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights format: magic 0x454D4244, int32 d, E, C; float32 emb[d][256][E], W[C][d*E], b[C]. */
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
    int d = hd[1], E = hd[2], C = hd[3];
    long emb_count = (long)d * 256 * E;
    long W_count = (long)C * d * E;
    long b_count = C;
    long expected = 16 + 4L * (emb_count + W_count + b_count);
    if (C < 1 || C > 256 || nw != expected) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + emb_count;
    const float *b = W + W_count;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(cat + (long)j * E, src, sizeof(float) * E);
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = W + (long)c * d * E;
            for (int w = 0; w < d * E; w++) sum += cat[w] * wc[w];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```