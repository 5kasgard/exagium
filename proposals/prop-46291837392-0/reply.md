```hypothesis
We propose "label-emb", a linear model on top of learned embeddings for each feature value. By representing each of the 256 possible values per feature with a dense vector (size E=8), the model captures similarities between categories and ordinal bins, reducing overfitting compared to one-hot linear while adding minimal inference cost (14*E multiply-adds). We expect it to beat label-linear (0.8524) on dev accuracy. If it does not exceed 0.8524, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

GRID_E = [4, 8, 16]
GRID_LR = [0.1, 0.05, 0.01]
MOMENTUM = 0.9
L2 = 1e-4
BATCH = 64
SEARCH_EPOCHS = 20
FINAL_EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, d, C, E, lr, epochs, rng):
    n = X.shape[0]
    emb = rng.normal(0, 1.0/math.sqrt(E), size=(d, 256, E)).astype(np.float32)
    W = rng.normal(0, 1.0/math.sqrt(d*E), size=(d*E, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    v_emb = np.zeros_like(emb)
    v_W = np.zeros_like(W)
    v_b = np.zeros_like(b)
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X[idx]
            yb = y[idx]
            bsize = len(idx)
            concat = np.zeros((bsize, d*E), dtype=np.float32)
            for j in range(d):
                concat[:, j*E:(j+1)*E] = emb[j, Xb[:, j]]
            logits = concat @ W + b
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            dlogits = probs / bsize
            grad_W = concat.T @ dlogits + L2 * W
            grad_b = dlogits.sum(axis=0)
            grad_concat = dlogits @ W.T
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], Xb[:, j], grad_concat[:, j*E:(j+1)*E])
            grad_emb += L2 * emb
            v_emb = MOMENTUM * v_emb + lr * grad_emb
            v_W = MOMENTUM * v_W + lr * grad_W
            v_b = MOMENTUM * v_b + lr * grad_b
            emb -= v_emb
            W -= v_W
            b -= v_b
    return emb, W, b

def evaluate(X, y, emb, W, b):
    n = X.shape[0]
    d, _, E = emb.shape
    C = W.shape[1]
    correct = 0
    for s in range(0, n, BATCH):
        Xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        bsize = len(Xb)
        concat = np.zeros((bsize, d*E), dtype=np.float32)
        for j in range(d):
            concat[:, j*E:(j+1)*E] = emb[j, Xb[:, j]]
        logits = concat @ W + b
        preds = logits.argmax(axis=1)
        correct += (preds == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_config = None
    best_emb = best_W = best_b = None
    
    for E in GRID_E:
        for lr in GRID_LR:
            config_rng = np.random.default_rng(SEED + E*100 + int(lr*1000))
            emb, W, b = train_model(X_train, y_train, d, C, E, lr, SEARCH_EPOCHS, config_rng)
            acc = evaluate(X_tune, y_tune, emb, W, b)
            if acc > best_acc or (acc == best_acc and (E < best_config[0] or (E == best_config[0] and lr < best_config[1]))):
                best_acc = acc
                best_config = (E, lr)
                best_emb, best_W, best_b = emb, W, b
    
    print(f"Best config: E={best_config[0]}, lr={best_config[1]}, tune_acc={best_acc:.4f}", file=sys.stderr)
    
    final_rng = np.random.default_rng(SEED + 9999)
    emb, W, b = train_model(X, y, d, C, best_config[0], best_config[1], FINAL_EPOCHS, final_rng)
    
    magic = 0x454D424C
    out = struct.pack("<4i", magic, d, best_config[0], C)
    out += emb.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 14 || C != 2 || E <= 0 || E > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * E + 4L * d * E * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *emb = (float *)(wb + 16);
    float *W = emb + (long)d * 256 * E;
    float *b = W + (long)d * E * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = concat + j * E;
            for (int e = 0; e < E; e++) dst[e] = src[e];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int k = 0; k < d * E; k++) {
                sum += concat[k] * W[(long)k * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```