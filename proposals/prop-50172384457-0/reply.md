```hypothesis
The anomaly task involves 64-sample quantized sinusoids where 10% of windows contain a localized anomaly (spike, level shift, or frequency change). A small 1D convolutional network with shared byte embeddings can capture these local temporal patterns more effectively than per-position linear models (label-linear) while using far fewer parameters. The model uses an embedding layer (256→E), a single conv1d layer (kernel 3, F filters), ReLU, global average pooling, and a linear classifier. This should achieve higher dev accuracy than label-linear at similar or lower inference cost (≈2k parameters vs 32k). If dev accuracy does not improve by at least 0.5% over label-linear, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"E": 8, "F": 8, "lr": 3e-3, "epochs": 50},
    {"E": 8, "F": 16, "lr": 3e-3, "epochs": 50},
    {"E": 16, "F": 8, "lr": 3e-3, "epochs": 50},
    {"E": 16, "F": 16, "lr": 1e-3, "epochs": 50},
]
SEED = 1
BATCH = 64
L2 = 1e-4
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(E, F, C, rng):
    # embeddings: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv_weight: 3 x E x F
    conv_w = (rng.uniform(-1, 1, (3, E, F)) * math.sqrt(6.0 / (3*E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: F x C
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return [emb, conv_w, conv_b, lin_w, lin_b]

def forward(params, X_idx, y=None):
    emb, conv_w, conv_b, lin_w, lin_b = params
    # X_idx: (batch, 64) uint8
    batch, d = X_idx.shape
    # Embedding lookup
    X_emb = emb[X_idx]  # (batch, 64, E)
    E = emb.shape[1]
    F = conv_w.shape[2]
    C = lin_w.shape[1]
    # Conv1d valid: kernel 3 -> output length 62
    conv_out = np.zeros((batch, 62, F), np.float32)
    for k in range(3):
        conv_out += np.tensordot(X_emb[:, k:k+62], conv_w[k], axes=([2],[0]))  # (batch,62,E) x (E,F) -> (batch,62,F)
    conv_out += conv_b
    # ReLU
    hidden = np.maximum(conv_out, 0)
    # Global average pooling
    pooled = hidden.mean(axis=1)  # (batch, F)
    # Linear
    logits = pooled @ lin_w + lin_b  # (batch, C)
    # Softmax cross-entropy
    if y is not None:
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y] + 1e-12).mean()
        # L2 regularization
        for p in params:
            loss += L2 * 0.5 * (p*p).sum()
        return loss, probs, (X_emb, hidden, pooled)
    return logits, None, (X_emb, hidden, pooled)

def backward(params, X_idx, y, cache, probs):
    emb, conv_w, conv_b, lin_w, lin_b = params
    X_emb, hidden, pooled = cache
    batch, d = X_idx.shape
    E, F, C = emb.shape[1], conv_w.shape[2], lin_w.shape[1]
    # Gradient of loss w.r.t logits
    grad_logits = probs.copy()
    grad_logits[np.arange(batch), y] -= 1.0
    grad_logits /= batch
    # Linear
    grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
    grad_lin_b = grad_logits.sum(axis=0)
    grad_pooled = grad_logits @ lin_w.T  # (batch, F)
    # Global average pooling
    grad_hidden = grad_pooled[:, None, :] / 62.0  # (batch, 1, F) broadcast to (batch, 62, F)
    # ReLU
    grad_hidden *= (hidden > 0)
    # Conv1d
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = grad_hidden.sum(axis=(0,1))
    grad_X_emb = np.zeros_like(X_emb)
    for k in range(3):
        # grad_conv_w[k] = X_emb[:, k:k+62].transpose(0,2,1) @ grad_hidden  # (batch, E, 62) @ (batch, 62, F) -> (E, F) summed over batch
        # Efficient: for each batch, outer product
        for b in range(batch):
            grad_conv_w[k] += X_emb[b, k:k+62].T @ grad_hidden[b]  # (E,62) @ (62,F) -> (E,F)
        # grad_X_emb[:, k:k+62] += grad_hidden @ conv_w[k].T
        grad_X_emb[:, k:k+62] += grad_hidden @ conv_w[k].T
    grad_conv_w += L2 * conv_w
    # Embedding: accumulate gradients per index
    grad_emb = np.zeros_like(emb)
    np.add.at(grad_emb, X_idx.ravel(), grad_X_emb.reshape(-1, E))
    grad_emb += L2 * emb
    return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def evaluate(params, X_idx, y):
    logits, _, _ = forward(params, X_idx)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, cfg, rng):
    E, F, C = cfg["E"], cfg["F"], 2
    params = init_params(E, F, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = len(X_tr)
    t = 0
    best_val = 0
    best_params = None
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_tr[idx]
            y_batch = y_tr[idx]
            loss, probs, cache = forward(params, X_batch, y_batch)
            grads = backward(params, X_batch, y_batch, cache, probs)
            t += 1
            adam_step(params, grads, state, t, cfg["lr"])
        val_acc = evaluate(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    val_size = int(n * VAL_FRAC)
    # Split: last 20% for validation
    X_tr, X_val = X[:-val_size], X[-val_size:]
    y_tr, y_val = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_val_acc = -1
    best_params = None

    for cfg in GRID:
        # Use a deterministic sub-seed for each config
        cfg_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        val_acc, params = train_model(X_tr, y_tr, X_val, y_val, cfg, cfg_rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_model(X, y, X_val[:1], y_val[:1], best_cfg, full_rng)  # dummy val for interface
    emb, conv_w, conv_b, lin_w, lin_b = final_params
    E, F = best_cfg["E"], best_cfg["F"]
    d = X.shape[1]

    # Pack weights: magic, d, E, F, C
    magic = 0x434F4E31  # "CON1"
    header = struct.pack("<5i", magic, d, E, F, C)
    # Embeddings: 256 x E (row-major)
    emb_bytes = emb.astype("<f4").tobytes()
    # Conv weight: 3 x E x F (row-major: k, e, f)
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    # Linear weight: F x C
    lin_w_bytes = lin_w.astype("<f4").tobytes()
    lin_b_bytes = lin_b.astype("<f4").tobytes()

    out = header + emb_bytes + conv_w_bytes + conv_b_bytes + lin_w_bytes + lin_b_bytes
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || E <= 0 || F <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20 + 4L * (256L * E + 3L * E * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + 3L * E * F;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *X_emb = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * (d - 2) * F);  // 62 * F
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(X_emb + (long)j * E, e, E * sizeof(float));
        }

        // Conv1d valid, kernel 3 -> output length 62
        int out_len = d - 2;
        for (int t = 0; t < out_len; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < 3; kk++) {
                    const float *x_emb = X_emb + (long)(t + kk) * E;
                    const float *w = conv_w + ((long)kk * E + 0) * F + f;  // stride: [3][E][F]
                    for (int e = 0; e < E; e++) {
                        sum += x_emb[e] * w[e * F];
                    }
                }
                hidden[(long)t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += hidden[(long)t * F + f];
            pooled[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(X_emb); free(hidden); free(pooled); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```