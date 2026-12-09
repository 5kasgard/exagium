```hypothesis
Family: label-embmlp (positional embedding + small MLP). Each of the 16 context positions gets a learned 32-dim embedding per byte value; embeddings are summed and fed to a one-hidden-layer ReLU MLP (64 units) predicting 65 classes. This captures position-specific byte statistics and pairwise interactions via the hidden layer, outperforming n-grams on short-context character prediction. If dev accuracy ≤ 0.5157 or inference cost ≥ label-kn, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [(32, 0), (32, 32), (32, 64), (64, 0), (64, 32), (64, 64)]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
TUNE_EPOCHS = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, C, E, H, rng, epochs, verbose=False):
    d = X.shape[1]
    # Embedding tables: (d, 256, E)
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    # MLP weights
    if H:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Embedding lookup and sum over positions
            emb_sum = np.zeros((len(xb), E), np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j]]
            # Forward
            if H:
                a1 = emb_sum @ W1 + b1
                h = np.maximum(a1, 0)
                logits = h @ W2 + b2
            else:
                logits = emb_sum @ W1 + b1
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # Backprop
            if H:
                grad_h = grad_logits @ W2.T
                grad_h *= (a1 > 0)
                grad_W2 = h.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(0)
                grad_W1 = emb_sum.T @ grad_h + L2 * W1
                grad_b1 = grad_h.sum(0)
                # Embedding gradients
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(grad_emb[j], xb[:, j], grad_h)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = emb_sum.T @ grad_logits + L2 * W1
                grad_b1 = grad_logits.sum(0)
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(grad_emb[j], xb[:, j], grad_logits)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W1, grad_b1]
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

def eval_model(X, y, params, C):
    E = params[0].shape[2]
    H = params[2].shape[0] if len(params) == 5 else 0
    d = X.shape[1]
    emb_sum = np.zeros((X.shape[0], E), np.float32)
    for j in range(d):
        emb_sum += params[0][j, X[:, j]]
    if H:
        a1 = emb_sum @ params[1] + params[2]
        h = np.maximum(a1, 0)
        logits = h @ params[3] + params[4]
    else:
        logits = emb_sum @ params[1] + params[2]
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_EH = -1, None, None
    for E, H in GRID:
        rng_model = np.random.default_rng(SEED + E * 1000 + H)
        params = train_model(X_tr, y_tr, C, E, H, rng_model, TUNE_EPOCHS)
        acc = eval_model(X_va, y_va, params, C)
        if acc > best_acc:
            best_acc, best_params, best_EH = acc, params, (E, H)
    # Retrain on full data
    E, H = best_EH
    rng_full = np.random.default_rng(SEED + E * 1000 + H)
    params = train_model(X, y, C, E, H, rng_full, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    # Pack weights
    emb = params[0]  # (d, 256, E)
    magic = 0x454D424D  # 'EMBM'
    W = H if H else C
    # Flatten embeddings: d * 256 * E
    emb_flat = emb.transpose(0, 1, 2).reshape(-1).astype("<f4")
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        out = struct.pack("<5i", magic, d, E, H, C) + emb_flat.tobytes() \
              + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() \
              + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        W1, b1 = params[1], params[2]
        out = struct.pack("<5i", magic, d, E, H, C) + emb_flat.tobytes() \
              + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    long emb_sz = (long)d * 256 * E;
    long expected = 20 + 4 * emb_sz + 4 * (E * (H ? H : C) + (H ? H : C) + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + E * (H ? H : C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) emb_sum[e] = b1[e];
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += eptr[e];
        }
        const float *sc = emb_sum;
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b2[h];
                for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2 ? b2[c] : 0.0f;
                if (b2) sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
            sc = logits;
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * C + c];
                logits[c] = sum;
            }
            sc = logits;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```