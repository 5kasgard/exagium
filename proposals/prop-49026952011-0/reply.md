```hypothesis
Family: label-embed (per-pixel embedding / one-hot linear). Learns a full 256×C lookup table per pixel with L2 regularization, capturing non-linear pixel-value effects (e.g., ink saturation thresholds) that the rank-1 z-scored linear model cannot. Inference uses identical table-lookup structure as label-linear (64×10 adds/item), so cost stays ~5000 Ir/item. L2 is tuned on the 20% holdout to prevent overfitting the 163K parameters. Failure if dev accuracy ≤ 0.9613 or Ir/item > 6000.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
L2_GRID = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_grad(logits, y):
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def evaluate(T, b, X, y):
    scores = b.copy()
    for j in range(X.shape[1]):
        scores += T[j, X[:, j], :]
    return (scores.argmax(axis=1) == y).mean()

def train_split(T, b, X, y, idx, L2, rng, epochs):
    n = len(idx)
    m_T, v_T = np.zeros_like(T), np.zeros_like(T)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            xb = X[idx[batch_idx]]
            yb = y[idx[batch_idx]]
            scores = b.copy()
            for j in range(xb.shape[1]):
                scores += T[j, xb[:, j], :]
            g = softmax_grad(scores, yb)
            grad_T = np.zeros_like(T)
            for j in range(xb.shape[1]):
                vals = xb[:, j]
                for v in np.unique(vals):
                    mask = (vals == v)
                    grad_T[j, v, :] = g[mask].sum(axis=0)
            grad_T += L2 * T
            grad_b = g.sum(axis=0) + L2 * b
            t += 1
            for param, grad, m, v in [(T, grad_T, m_T, v_T), (b, grad_b, m_b, v_b)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return T, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    
    rng = np.random.default_rng(SEED)
    best_acc, best_L2 = -1, L2_GRID[0]
    best_T = best_b = None
    epochs_tune = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
    
    for L2 in L2_GRID:
        T = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
        b = np.zeros(C, np.float32)
        T, b = train_split(T, b, X, y, train_idx, L2, rng, epochs_tune)
        acc = evaluate(T, b, X[tune_idx], y[tune_idx])
        if acc > best_acc:
            best_acc, best_L2 = acc, L2
            best_T, best_b = T.copy(), b.copy()
    
    rng = np.random.default_rng(SEED)
    T = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    b = np.zeros(C, np.float32)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    T, b = train_split(T, b, X, y, np.arange(n), best_L2, rng, epochs_full)
    
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```