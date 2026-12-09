```hypothesis
Family: label-mlp-compact (single-hidden-layer MLP with tuned width 4–16, direct weight storage).
Why: The 64 ordinal pixel features (0–16) are z-scored; a small ReLU MLP on this dense input captures non-linearities that linear models miss. Direct weight storage (vs 256-entry lookup tables per pixel) reduces memory and compute: for H=8, ~3 KB weights vs 1 MB, and ~1 k FLOPs/item vs 262 k table loads. Tuning H on the last 20% of train avoids overfitting.
Failure signal: If dev accuracy ≤ 0.962 (label-linear) or Ir/item ≥ 6000 (label-linear cost), the family does not improve the Pareto frontier.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_va, y_va, d, C, H, rng):
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_tr = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X_tr[idx], y_tr[idx]
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_out = (probs / len(yy)).astype(np.float32)
            grad_W2 = h_relu.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T * (h > 0)
            grad_W1 = x.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    h = X_va @ W1 + b1
    h_relu = np.maximum(h, 0)
    logits = h_relu @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y_va).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    # Z-score on full training set (no leakage)
    means = X_bytes.astype(np.float64).mean(axis=0).astype(np.float32)
    stds = X_bytes.astype(np.float64).std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - means) / stds)

    # 80/20 split in file order
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    # Tune H on validation split
    best_H, best_acc, best_params = 8, -1.0, None
    for H in (4, 8, 12, 16):
        rng = np.random.default_rng(SEED * 100 + H)
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, C, H, rng)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # Retrain on all data with best_H
    H = best_H
    rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, X, y, d, C, H, rng)  # validation unused
    W1, b1, W2, b2 = final_params

    # Export compact format: magic, d, H, C; means[d], stds[d]; W1[d*H], b1[H], W2[H*C], b2[C] (all float32 LE)
    magic = 0x434C504D  # 'MPLC'
    out = struct.pack("<4i", magic, d, H, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434C504D) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 10 || H < 1 || H > 64) { fprintf(stderr, "bad weights: invalid dims\n"); return 3; }

    long expected = 16 + 4L * (2L * d + (long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *means = ptr; ptr += d;
    float *stds = ptr; ptr += d;
    float *W1 = ptr; ptr += (long)d * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) {
                float z = (xi[j] - means[j]) / stds[j];
                sum += z * W1[(long)j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(scores);
    if (x) free(x);
    free(wb);
    return 0;
}
```