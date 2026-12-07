```hypothesis
Family: label-embed (embedding + shallow MLP). Each of the 14 byte-valued features gets a learned D-dimensional embedding; the 14 embeddings are summed and passed through one ReLU hidden layer of size H (or directly to output if H=0). This captures ordinal proximity and categorical similarity that one-hot linear models miss, while staying extremely small (≈30k parameters) and fast. Hyperparameters (D, H, lr) are chosen on the last 20% of train.in, then retrained on all data. Failure: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed seed for reproducibility
SEED = 1
# Hyperparameter grid (searched on tuning split)
D_CHOICES = [8, 16]
H_CHOICES = [0, 16, 32]
LR_CHOICES = [0.03, 0.1]
EPOCHS_TUNE = 15
EPOCHS_FULL = 30
BATCH = 128
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, d, C, D, H, lr, epochs, rng):
    n = X.shape[0]
    # Embeddings: list of (256, D) per feature
    E = [rng.uniform(-0.1, 0.1, (256, D)).astype(np.float32) for _ in range(d)]
    if H:
        W1 = rng.uniform(-0.1, 0.1, (D, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = E + [W1, b1, W2, b2]
    else:
        W_out = rng.uniform(-0.1, 0.1, (D, C)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = E + [W_out, b_out]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            # Sum embeddings
            emb_sum = np.zeros((len(xb), D), np.float32)
            for j in range(d):
                emb_sum += E[j][xb[:, j]]
            if H:
                h_pre = emb_sum @ W1 + b1
                h = np.maximum(h_pre, 0)
                logits = h @ W2 + b2
            else:
                logits = emb_sum @ W_out + b_out
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)  # gradient of loss w.r.t logits
            # Backward
            grads = [np.zeros_like(p) for p in params]
            if H:
                # grads for W2, b2
                grads[-2] = h.T @ probs
                grads[-1] = probs.sum(0)
                # grad for h
                gh = probs @ W2.T
                # ReLU
                gh[h_pre <= 0] = 0
                # grads for W1, b1
                grads[-4] = emb_sum.T @ gh
                grads[-3] = gh.sum(0)
                # grad for emb_sum
                g_emb = gh @ W1.T
            else:
                grads[-2] = emb_sum.T @ probs
                grads[-1] = probs.sum(0)
                g_emb = probs @ W_out.T
            # Embedding gradients
            for j in range(d):
                # g_emb shape (batch, D), xb[:,j] indices
                # accumulate gradient for each embedding row
                # We'll use np.add.at
                np.add.at(grads[j], xb[:, j], g_emb)
            # L2 regularization on all weights except embeddings? Apply to all for simplicity
            for i, p in enumerate(params):
                grads[i] += L2 * p
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_model(X, y, d, C, D, H, params):
    n = X.shape[0]
    E = params[:d]
    if H:
        W1, b1, W2, b2 = params[d:]
    else:
        W_out, b_out = params[d:]
    emb_sum = np.zeros((n, D), np.float32)
    for j in range(d):
        emb_sum += E[j][X[:, j]]
    if H:
        h = np.maximum(emb_sum @ W1 + b1, 0)
        logits = h @ W2 + b2
    else:
        logits = emb_sum @ W_out + b_out
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_cfg = None

    for D in D_CHOICES:
        for H in H_CHOICES:
            for lr in LR_CHOICES:
                params = train_model(X_tr, y_tr, d, C, D, H, lr, EPOCHS_TUNE, rng)
                acc = eval_model(X_tune, y_tune, d, C, D, H, params)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (D, H, lr)
                    best_params = params
    print(f"Best tuning config: D={best_cfg[0]}, H={best_cfg[1]}, lr={best_cfg[2]}, acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    D, H, lr = best_cfg
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params = train_model(X, y, d, C, D, H, lr, EPOCHS_FULL, rng)

    # Serialize weights
    # Format: magic, d, D, H, C, then embeddings (d * 256 * D floats), then W1,b1,W2,b2 or W_out,b_out
    magic = 0x454D4245  # "EMBE"
    out = struct.pack("<5i", magic, d, D, H, C)
    for j in range(d):
        out += final_params[j].astype("<f4").tobytes()
    if H:
        out += final_params[d].astype("<f4").tobytes()   # W1
        out += final_params[d+1].astype("<f4").tobytes() # b1
        out += final_params[d+2].astype("<f4").tobytes() # W2
        out += final_params[d+3].astype("<f4").tobytes() # b2
    else:
        out += final_params[d].astype("<f4").tobytes()   # W_out
        out += final_params[d+1].astype("<f4").tobytes() # b_out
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4245) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 14 || D <= 0 || D > 256 || H < 0 || H > 256 || C != 2) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    // Expected weight size:
    // embeddings: d * 256 * D floats
    // if H>0: W1 (D*H), b1 (H), W2 (H*C), b2 (C)
    // else: W_out (D*C), b_out (C)
    size_t emb_floats = (size_t)d * 256 * D;
    size_t extra_floats = H ? (size_t)D * H + H + (size_t)H * C + C : (size_t)D * C + C;
    size_t total_floats = emb_floats + extra_floats;
    if (nw != 20 + (long)total_floats * 4) {
        fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, 20 + total_floats * 4);
        return 3;
    }
    const float *weights = (const float *)(wb + 20);
    const float *E = weights;  // d * 256 * D
    const float *W1 = E + emb_floats;
    const float *b1 = W1 + (H ? (size_t)D * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (size_t)H * C : 0);
    const float *W_out = W1;   // when H==0, W1 points to W_out
    const float *b_out = b1;   // when H==0, b1 points to b_out

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Zero emb_sum
        for (int j = 0; j < D; j++) emb_sum[j] = 0.0f;
        // Sum embeddings
        for (int j = 0; j < d; j++) {
            const float *e = E + ((size_t)j * 256 + xi[j]) * D;
            for (int v = 0; v < D; v++) emb_sum[v] += e[v];
        }
        if (H) {
            // Hidden layer: ReLU(emb_sum @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int v = 0; v < D; v++) sum += emb_sum[v] * W1[(size_t)v * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            // Direct linear
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int v = 0; v < D; v++) sum += emb_sum[v] * W_out[(size_t)v * C + c];
                logits[c] = sum;
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```