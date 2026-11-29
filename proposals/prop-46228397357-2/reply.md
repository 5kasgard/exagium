```hypothesis
Family: label-embed. Learns a per-position byte embedding (size E) summed across 16 positions, followed by a linear layer to 65 classes. This low-rank factorization of the linear weight matrix captures position-specific byte statistics with far fewer parameters (16*256*E + E*65) than label-linear (16*256*65). It should beat label-linear because embeddings share statistical strength across positions and bytes. If dev accuracy does not exceed label-linear (0.3375), the task may not benefit from distributed representations or the chosen E values are insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_E = [16, 32, 64, 128]

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_loop(E, X, y, C, rng):
    d = X.shape[1]
    n = X.shape[0]
    embeddings = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / (E + C))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [embeddings, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)
            h = np.zeros((B, E), np.float32)
            for j in range(d):
                h += embeddings[j, xb[:, j]]
            logits = h @ W + b
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)
            grad_W = h.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W.T
            grad_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                np.add.at(grad_embeddings[j], xb[:, j], grad_h)
            grad_embeddings += L2 * embeddings
            grads = [grad_embeddings, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return embeddings, W, b

def eval_acc(E, X, y, C, embeddings, W, b):
    d = X.shape[1]
    n = X.shape[0]
    h = np.zeros((n, E), np.float32)
    for j in range(d):
        h += embeddings[j, X[:, j]]
    logits = h @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    best_E = None
    best_acc = -1.0
    for E in CANDIDATE_E:
        rng = np.random.default_rng(SEED + E)
        embeddings, W, b = train_loop(E, X_tr, y_tr, C, rng)
        acc = eval_acc(E, X_val, y_val, C, embeddings, W, b)
        print(f"E={E}, val_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_E = E
    print(f"Best E={best_E}, retraining on full data...", file=sys.stderr)
    rng = np.random.default_rng(SEED + best_E)
    embeddings, W, b = train_loop(best_E, X, y, C, rng)
    magic = 0x454D4244
    out = struct.pack("<4i", magic, d, best_E, C)
    out += embeddings.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || E < 1) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16 + 4L * ((long)d * 256 * E + (long)E * C + C);
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected);
        return 3;
    }
    const float *embeddings = (const float *)(hd + 4);
    const float *W = embeddings + (long)d * 256 * E;
    const float *b = W + (long)E * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) acc[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *emb = embeddings + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) acc[e] += emb[e];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int e = 0; e < E; e++) sum += acc[e] * W[(long)e * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc);
    free(scores);
    return 0;
}
```