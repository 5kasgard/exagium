```hypothesis
Family: label-emb (embedding + linear or 1-hidden-layer MLP). Treat all 14 bytes as categorical (256 values each), learn a per-feature embedding table (dim E), sum embeddings, then a linear head (or +ReLU hidden layer of size H). This captures feature interactions cheaply and should beat label-linear's one-hot linear model at similar cost. Tuning E in {8,16,32} and H in {0,8,16} on the last 20% of train.in. Failure: dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-mlp16 (2325).
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameter grid (tuned on last 20% of train.in)
E_CHOICES = [8, 16, 32]
H_CHOICES = [0, 8, 16]
LR_CHOICES = [1e-3, 3e-3]
SEED = 1
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_eval(X, y, val_idx, E, H, lr, epochs, rng):
    n, d = X.shape
    C = 2
    # embeddings: d x 256 x E
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    if H == 0:
        W_out = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [emb, W_out, b_out]
    else:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    train_idx = np.setdiff1d(np.arange(n), val_idx)
    for _ in range(epochs):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = train_idx[order[s:s+BATCH]]
            xb, yb = X[idx], y[idx]
            # forward
            emb_sum = np.zeros((len(xb), E), np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j]]
            if H == 0:
                logits = emb_sum @ W_out + b_out
            else:
                hidden = np.maximum(emb_sum @ W1 + b1, 0)
                logits = hidden @ W2 + b2
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            if H == 0:
                grad_W_out = emb_sum.T @ probs + L2 * W_out
                grad_b_out = probs.sum(0)
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(grad_emb[j], xb[:, j], probs @ W_out.T)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W_out, grad_b_out]
            else:
                grad_W2 = hidden.T @ probs + L2 * W2
                grad_b2 = probs.sum(0)
                grad_hidden = probs @ W2.T
                grad_hidden *= (hidden > 0)
                grad_W1 = emb_sum.T @ grad_hidden + L2 * W1
                grad_b1 = grad_hidden.sum(0)
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(grad_emb[j], xb[:, j], grad_hidden @ W1.T)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # validation accuracy
    emb_sum = np.zeros((len(val_idx), E), np.float32)
    for j in range(d):
        emb_sum += emb[j, X[val_idx, j]]
    if H == 0:
        logits = emb_sum @ W_out + b_out
    else:
        hidden = np.maximum(emb_sum @ W1 + b1, 0)
        logits = hidden @ W2 + b2
    preds = logits.argmax(1)
    return (preds == y[val_idx]).mean(), params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    val_idx = np.arange(n - val_size, n)
    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for E in E_CHOICES:
        for H in H_CHOICES:
            for lr in LR_CHOICES:
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / (n - val_size)))
                acc, params = train_eval(X, y, val_idx, E, H, lr, epochs, rng)
                if acc > best_acc:
                    best_acc, best_cfg, best_params = acc, (E, H, lr), params
    # retrain on full data
    E, H, lr = best_cfg
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, np.array([], dtype=int), E, H, lr, epochs, rng)
    # export
    emb = final_params[0]
    d, _, E = emb.shape
    C = 2
    magic = 0x454D4244  # 'EMBD'
    if H == 0:
        W_out, b_out = final_params[1], final_params[2]
        out = struct.pack("<5i", magic, d, E, C, 0)
        out += emb.astype("<f4").tobytes()
        out += W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    else:
        W1, b1, W2, b2 = final_params[1], final_params[2], final_params[3], final_params[4]
        out = struct.pack("<5i", magic, d, E, C, H)
        out += emb.astype("<f4").tobytes()
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], H = hd[4];
    if (C != 2 || d != 14 || E < 1 || E > 32 || (H != 0 && H != 8 && H != 16)) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (H ? (long)E * H + H + (long)H * C + C : (long)E * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (H ? (long)E * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (long)H * C : 0);
    if (!H) { W2 = W1; b2 = b1; } /* reuse names: W1=W_out, b1=b_out when H=0 */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) emb_sum[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += eptr[e];
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float v = b1[h];
                for (int e = 0; e < E; e++) v += emb_sum[e] * W1[(long)e * H + h];
                hidden[h] = v > 0.0f ? v : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float v = b2[c];
                for (int h = 0; h < H; h++) v += hidden[h] * W2[(long)h * C + c];
                logits[c] = v;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float v = b2[c];
                for (int e = 0; e < E; e++) v += emb_sum[e] * W2[(long)e * C + c];
                logits[c] = v;
            }
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```