```hypothesis
Family: label-emb (linear on learned embeddings). Each of the 14 byte features gets a dense embedding vector of size E (tuned on the last 20% of train.in). The embeddings are concatenated and fed to a linear classifier. This captures cross-feature interactions through the shared embedding space while staying parameter-efficient. It should beat label-linear by learning richer representations; if the embedding dimension is too small to capture necessary information, it will underperform label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_E = [2, 4, 8, 16]  # embedding sizes to try on tuning split
MAGIC = 0x454D424C  # "EMBL"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, E, C, rng, n_samples):
    d = X.shape[1]
    n = X.shape[0]
    # parameters
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # gather embeddings
            Z = np.empty((bsz, d * E), np.float32)
            for j in range(d):
                Z[:, j*E:(j+1)*E] = emb[j, xb[:, j]]
            # forward
            logits = Z @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz
            # gradients
            grad_W_out = Z.T @ grad_logits + 2 * L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_Z = grad_logits @ W_out.T
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_Z[:, j*E:(j+1)*E])
            grad_emb += 2 * L2 * emb
            grads = [grad_emb, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # compute T = emb @ W_out_block for each feature
    T = np.empty((d, 256, C), np.float32)
    for j in range(d):
        T[j] = emb[j] @ W_out[j*E:(j+1)*E]
    return T, b_out

def accuracy(X, y, T, b_out):
    d = X.shape[1]
    n = X.shape[0]
    logits = np.tile(b_out, (n, 1))
    for j in range(d):
        logits += T[j, X[:, j]]
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    # split: last 20% for tuning
    tune_size = n // 5
    train_size = n - tune_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_tune, y_tune = X[train_size:], y[train_size:]
    rng = np.random.default_rng(SEED)
    best_E, best_acc = None, -1.0
    for E in CANDIDATE_E:
        T, b_out = train_model(X_train, y_train, E, C, rng, n_samples=SAMPLES)
        acc = accuracy(X_tune, y_tune, T, b_out)
        if acc > best_acc:
            best_acc, best_E = acc, E
    # retrain on all data
    rng = np.random.default_rng(SEED)
    T, b_out = train_model(X, y, best_E, C, rng, n_samples=SAMPLES)
    # save weights
    out = struct.pack("<4i", MAGIC, d, best_E, C)
    out += T.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b_out = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) logits[c] = b_out[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```