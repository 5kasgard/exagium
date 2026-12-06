```hypothesis
Family: label-dense-mlp (dense one-hidden-layer MLP with input normalization).
Why: The 8x8 optdigits pixels have local spatial structure that a linear per-pixel table cannot capture. A small dense MLP (64→32→10) with ReLU can learn simple feature interactions (e.g., strokes, loops) while staying extremely fast: two tiny matmuls per item. With Adam (lr=3e-3, L2=1e-4) and 32 hidden units it should exceed label-linear's 0.9613 and approach label-mlp16's 0.9770 at lower CPU cost than GBDT/kNN.
Failure signal: Dev accuracy ≤ 0.962 (no meaningful gain over linear) or instruction count ≥ 2× label-linear.
```

```python
"""label-dense-mlp: dense MLP (64 -> H -> 10) with per-pixel z-score normalization.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x444D4C31 ('DML1'), d, H, C
  float32 mean[d], std[d]
  float32 W1[d*H], b1[H], W2[H*C], b2[C]  (row-major)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CANDIDATES = [16, 32, 64]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_mlp(X, y, d, H, C, rng):
    n = X.shape[0]
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            # forward
            a = x @ W1 + b1
            h = np.maximum(a, 0, dtype=np.float32)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = x.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params):
    W1, b1, W2, b2 = params
    a = X @ W1 + b1
    h = np.maximum(a, 0, dtype=np.float32)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    n_all = len(y_all)
    split = int(0.8 * n_all)  # last 20% for tuning
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    # per-pixel normalization on training portion
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    def normalize(X):
        return ((X.astype(np.float32) - mean) / std).astype(np.float32)

    X_tr_n = normalize(X_tr)
    X_tune_n = normalize(X_tune)

    rng = np.random.default_rng(SEED)
    best_H, best_acc = H_CANDIDATES[0], -1.0
    for H in H_CANDIDATES:
        params = train_mlp(X_tr_n, y_tr, d, H, C, rng)
        acc = evaluate(X_tune_n, y_tune, params)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # retrain on all data with best_H
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_all_n = ((X_all.astype(np.float32) - mean_full) / std_full).astype(np.float32)
    params = train_mlp(X_all_n, y_all, d, best_H, C, rng)
    W1, b1, W2, b2 = params

    # write weights
    magic = 0x444D4C31  # 'DML1'
    out = struct.pack("<4i", magic, d, best_H, C)
    out += mean_full.tobytes() + std_full.tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dense-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0-9).
 * Weights format (little-endian):
 *   int32 magic=0x444D4C31, d, H, C
 *   float32 mean[d], std[d]
 *   float32 W1[d*H], b1[H], W2[H*C], b2[C]  (row-major)
 */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x444D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16L + 4L*(2L*d + (long)d*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W1   = std  + d;
    const float *b1   = W1   + (long)d * H;
    const float *W2   = b1   + H;
    const float *b2   = W2   + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld: %u bytes != %d\n", i, k, d); return 3; }

        // hidden = ReLU( (x-mean)/std * W1 + b1 )
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            float xn = (xi[j] - mean[j]) / std[j];
            const float *w = W1 + (long)j * H;
            for (int h = 0; h < H; h++) hidden[h] += xn * w[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```