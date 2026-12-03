```hypothesis
Family: label-emb (embedding + linear). Treat all 14 byte columns as categorical, learn a small dense embedding per feature value, then a linear classifier on the concatenated embeddings. This captures similarities between categories that one-hot cannot, while staying faster than an MLP because the final layer is tiny. If dev accuracy does not exceed label-linear (0.8524), the hypothesis fails.
```
```python
"""label-emb: embedding + linear for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Chooses embedding dim D on the last 20% of train.in (tuning split), then trains on all train.
Exports: magic 0x454D4201, d, D, C; float32 E[d][256][D], W[d*D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_D = [2, 4, 8, 16]  # embedding dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X_tr, y_tr, X_val, y_val, d, D, C, rng):
    """Train on (X_tr, y_tr), return (E, W, b, val_acc)."""
    n_tr = X_tr.shape[0]
    # init
    E = rng.normal(0, 0.01, (d, 256, D)).astype(np.float32)
    k = d * D
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (bs, d) uint8
        bs = Xb.shape[0]
        emb = np.zeros((bs, k), np.float32)
        for j in range(d):
            emb[:, j*D:(j+1)*D] = E[j, Xb[:, j]]
        logits = emb @ W + b
        return logits, emb

    def loss_grad(logits, yb, emb):
        # softmax cross-entropy gradient
        bs = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(bs), yb] -= 1.0
        probs /= bs
        grad_W = emb.T @ probs + L2 * W
        grad_b = probs.sum(axis=0)
        # gradient wrt embeddings
        grad_emb = probs @ W.T  # (bs, k)
        grad_E = np.zeros_like(E)
        for j in range(d):
            np.add.at(grad_E[j], Xb[:, j], grad_emb[:, j*D:(j+1)*D])
        grad_E += L2 * E
        return [grad_E, grad_W, grad_b]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, emb = forward(Xb)
            grads = loss_grad(logits, yb, emb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # validation accuracy
    logits_val, _ = forward(X_val)
    pred = logits_val.argmax(axis=1)
    acc = (pred == y_val).mean()
    return E, W, b, acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)  # last 20% is tuning split (file order)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_D, best_acc, best_params = None, -1.0, None
    for D in CANDIDATE_D:
        E, W, b, acc = train_model(X_tr, y_tr, X_val, y_val, d, D, C, rng)
        if acc > best_acc:
            best_acc, best_D, best_params = acc, D, (E, W, b)

    # retrain on full data with best_D
    rng = np.random.default_rng(SEED)
    E, W, b, _ = train_model(X, y, X[:1], y[:1], d, best_D, C, rng)  # dummy val

    # pack weights
    magic = 0x454D4201  # 'EMB\1'
    out = struct.pack("<4i", magic, d, best_D, C)
    out += best_params[0].astype("<f4").tobytes()  # E [d,256,D]
    out += best_params[1].astype("<f4").tobytes()  # W [d*D, C]
    out += best_params[2].astype("<f4").tobytes()  # b [C]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D4201) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *ej = E + ((long)j * 256 + xi[j]) * D;
            const float *wj = W + (long)j * D * C;
            for (int u = 0; u < D; u++) {
                float e = ej[u];
                for (int c = 0; c < C; c++) acc[c] += e * wj[(long)u * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```