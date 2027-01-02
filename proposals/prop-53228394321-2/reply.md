```hypothesis
Propose a two-layer ReLU MLP (family "label-mlp2s") with hidden sizes tuned on the last 20% of train.in.
The 8x8 optdigits pixels have simple non-linear structure; a small MLP (e.g., 32→16) captures this with far fewer operations than GBDT.
Expect dev accuracy > 0.9791 (beating label-gbdt) at < 20k instructions/item. If accuracy ≤ 0.979 or cost > 40k, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
H1_CANDIDATES = [16, 32, 48]
H2_CANDIDATES = [8, 16, 24]
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def preprocess(X):
    means = X.mean(axis=0, dtype=np.float64)
    stds = X.std(axis=0, dtype=np.float64)
    stds[stds == 0] = 1.0
    return (X - means) / stds, means, stds

def train_mlp(X, y, H1, H2, C, rng):
    n, d = X.shape
    W1 = rng.normal(0, math.sqrt(2.0/d), size=(d, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0/H2), size=(H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            h1 = x @ W1 + b1
            a1 = np.maximum(h1, 0)
            h2 = a1 @ W2 + b2
            a2 = np.maximum(h2, 0)
            logits = a2 @ W3 + b3
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            grad_a2 = grad_logits @ W3.T
            grad_h2 = grad_a2 * (h2 > 0)
            grad_a1 = grad_h2 @ W2.T
            grad_h1 = grad_a1 * (h1 > 0)
            grad_W3 = a2.T @ grad_logits + L2 * W3
            grad_b3 = grad_logits.sum(0)
            grad_W2 = a1.T @ grad_h2 + L2 * W2
            grad_b2 = grad_h2.sum(0)
            grad_W1 = x.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(X, y, params):
    W1, b1, W2, b2, W3, b3 = params
    h1 = X @ W1 + b1
    a1 = np.maximum(h1, 0)
    h2 = a1 @ W2 + b2
    a2 = np.maximum(h2, 0)
    logits = a2 @ W3 + b3
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X_all)
    split = int(0.8 * n)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]
    X_train_norm, means, stds = preprocess(X_train.astype(np.float64))
    X_tune_norm = (X_tune.astype(np.float64) - means) / stds
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_H1, best_H2 = -1, None, 0, 0
    for H1 in H1_CANDIDATES:
        for H2 in H2_CANDIDATES:
            params = train_mlp(X_train_norm, y_train, H1, H2, C, rng)
            acc = evaluate(X_tune_norm, y_tune, params)
            if acc > best_acc:
                best_acc, best_params, best_H1, best_H2 = acc, params, H1, H2
    X_all_norm, means, stds = preprocess(X_all.astype(np.float64))
    rng = np.random.default_rng(SEED)
    W1, b1, W2, b2, W3, b3 = train_mlp(X_all_norm, y_all, best_H1, best_H2, C, rng)
    inv_std = 1.0 / stds
    W1_adj = (W1.T * inv_std).T
    b1_adj = b1 - (means * inv_std) @ W1
    d = X_all.shape[1]
    magic = 0x4D4C5032
    out = struct.pack("<5i", magic, d, best_H1, best_H2, C)
    out += W1_adj.astype("<f4").tobytes()
    out += b1_adj.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * ((long)d*H1 + H1 + (long)H1*H2 + H2 + (long)H2*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (long)d * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *out_buf = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int ii = 0; ii < d; ii++) sum += xi[ii] * W1[(long)ii * H1 + j];
            h1_buf[j] = sum > 0.0f ? sum : 0.0f;
        }
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int ii = 0; ii < H1; ii++) sum += h1_buf[ii] * W2[(long)ii * H2 + j];
            h2_buf[j] = sum > 0.0f ? sum : 0.0f;
        }
        for (int j = 0; j < C; j++) {
            float sum = b3[j];
            for (int ii = 0; ii < H2; ii++) sum += h2_buf[ii] * W3[(long)ii * C + j];
            out_buf[j] = sum;
        }
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (out_buf[j] > out_buf[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```