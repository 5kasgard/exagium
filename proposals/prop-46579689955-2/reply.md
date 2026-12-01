```hypothesis
Family: label-emb. Uses position-specific character embeddings (dim E) concatenated and fed to a linear output layer.
Why: Captures pairwise interactions via shared embedding space, drastically reduces parameters vs. one-hot linear (41k vs 266k for E=8), and should generalize better on small data while being faster at inference.
Failure: If dev accuracy ≤ 0.3375 (label-linear) or inference cost ≥ label-linear, the family does not improve.
```

```python
"""label-emb: position-specific embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
EMB_DIMS = [4, 8, 16, 32]  # candidates for tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, d, C, E, rng, steps):
    # embeddings: list of d arrays (256, E)
    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32) for _ in range(d)]
    W = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = emb + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward: concatenate embeddings
            h = np.zeros((len(yb), d * E), np.float32)
            for j in range(d):
                h[:, j*E:(j+1)*E] = emb[j][xb[:, j]]
            logits = h @ W + b
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # gradients
            gW = h.T @ probs + L2 * W
            gb = probs.sum(axis=0)
            geh = probs @ W.T  # (batch, d*E)
            gemb = [np.zeros((256, E), np.float32) for _ in range(d)]
            for j in range(d):
                slice_ = geh[:, j*E:(j+1)*E]
                np.add.at(gemb[j], xb[:, j], slice_)
                gemb[j] += L2 * emb[j]
            grads = gemb + [gW, gb]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return emb, W, b

def eval_model(X, y, d, C, E, emb, W, b):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb, yb = X[s:s+1024], y[s:s+1024]
        h = np.zeros((len(yb), d * E), np.float32)
        for j in range(d):
            h[:, j*E:(j+1)*E] = emb[j][xb[:, j]]
        logits = h @ W + b
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    best_E, best_acc = None, -1.0
    for E in EMB_DIMS:
        emb, W, b = train_model(X_tr, y_tr, d, C, E, rng, steps)
        acc = eval_model(X_va, y_va, d, C, E, emb, W, b)
        if acc > best_acc:
            best_acc, best_E = acc, E
    # retrain on full data
    steps_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb, W, b = train_model(X, y, d, C, best_E, rng, steps_full)
    # write weights.bin
    # magic "EMBL" = 0x4C424D45 little-endian
    magic = 0x4C424D45
    header = struct.pack("<4I", magic, d, best_E, C)
    # embeddings: d * 256 * E floats
    emb_bytes = b"".join(e.astype("<f4").tobytes() for e in emb)
    # output weights: C * (d*E) floats (row-major: each class has d*E weights)
    W_bytes = W.T.astype("<f4").tobytes()  # shape (C, d*E)
    b_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + W_bytes + b_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: uint32 magic(0x4C424D45), d, E, C; then d*256*E float32 embeddings (per position),
 * then C*(d*E) float32 output weights (row-major: class-major), then C float32 biases. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C != 65 || E <= 0 || E > 256) { fprintf(stderr, "bad header values\n"); return 3; }
    size_t emb_floats = (size_t)d * 256 * E;
    size_t W_floats = (size_t)C * d * E;
    size_t b_floats = C;
    size_t total_bytes = 16 + (emb_floats + W_floats + b_floats) * 4;
    if (nw != (long)total_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + emb_floats;
    const float *b = W + W_floats;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(h + j * E, e, E * sizeof(float));
        }
        // linear layer: scores = b + h @ W^T  (W is C x (d*E) row-major)
        memcpy(scores, b, C * sizeof(float));
        for (int c = 0; c < C; c++) {
            const float *wc = W + (size_t)c * d * E;
            float sum = 0.0f;
            for (int w = 0; w < d * E; w++) sum += h[w] * wc[w];
            scores[c] += sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```