```hypothesis
Family: label-conv1d (1D convolutional network with weight sharing).
Why: The anomaly types (spike, level shift, frequency change) are local temporal patterns that are translation-invariant in the time domain. A 1D CNN with weight sharing can learn filters (e.g., second-difference for spikes, first-difference for shifts) that detect these patterns regardless of position, while the sinusoidal background varies in phase. Label-linear uses per-position independent weights and cannot exploit local context.
Failure signal: If dev accuracy does not exceed label-linear by >1% (absolute), the added complexity is not justified.
```
```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (256 x E) -> Conv1D (kernel K, E in, F out, ReLU) -> GlobalAvgPool -> Linear (F -> C).
Deterministic (seed 1), single thread, Adam, L2. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys
import numpy as np

# Base hyperparameters (will be tuned on validation split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 30
SAMPLES = 600000

# Grid for tuning (E, K, F)
GRID = [(4, 3, 16), (4, 3, 32), (8, 3, 16), (8, 5, 16)]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Conv1D:
    def __init__(self, d, E, K, F, C, rng):
        self.d, self.E, self.K, self.F, self.C = d, E, K, F, C
        self.emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
        self.conv_w = (rng.uniform(-1, 1, (K, E, F)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
        self.conv_b = np.zeros(F, np.float32)
        self.fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        self.fc_b = np.zeros(C, np.float32)

    def forward(self, x_bytes):
        """x_bytes: (N, d) uint8 -> logits (N, C), cache for backward"""
        N = x_bytes.shape[0]
        # Embedding lookup: (N, d, E)
        emb_seq = self.emb[x_bytes]
        # Conv1D: (N, d-K+1, F)
        out_len = self.d - self.K + 1
        conv_out = np.zeros((N, out_len, self.F), np.float32)
        for i in range(out_len):
            # einsum: nke, kef -> nf
            conv_out[:, i, :] = np.einsum('nke,kef->nf', emb_seq[:, i:i+self.K, :], self.conv_w) + self.conv_b
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling: (N, F)
        pooled = relu_out.mean(axis=1)
        # Linear
        logits = pooled @ self.fc_w + self.fc_b
        cache = (emb_seq, conv_out, relu_out, pooled)
        return logits, cache

    def loss_grad(self, logits, y):
        """Cross-entropy gradient w.r.t logits: (N, C)"""
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N  # (N, C)

    def backward(self, x_bytes, y, cache, grad_logits):
        emb_seq, conv_out, relu_out, pooled = cache
        N = x_bytes.shape[0]
        out_len = self.d - self.K + 1

        # FC grad
        self.fc_w_grad = pooled.T @ grad_logits + L2 * self.fc_w
        self.fc_b_grad = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ self.fc_w.T  # (N, F)

        # Pooling grad (average)
        grad_relu = grad_pooled[:, None, :] / out_len  # (N, 1, F) -> broadcast to (N, out_len, F)

        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)  # (N, out_len, F)

        # Conv grad
        self.conv_w_grad = np.zeros_like(self.conv_w)
        self.conv_b_grad = grad_conv.sum(axis=(0, 1))
        grad_emb_seq = np.zeros_like(emb_seq)  # (N, d, E)

        for i in range(out_len):
            # conv_w grad: sum_n emb_seq[n, i:i+K, :].T @ grad_conv[n, i, :]
            # emb_seq[n, i:i+K, :] is (K, E), grad_conv[n, i, :] is (F)
            # We need (K, E, F) += sum_n (K, E, 1) * (1, 1, F)
            # Vectorized over n:
            # grad_conv[:, i, :] is (N, F)
            # emb_seq[:, i:i+K, :] is (N, K, E)
            # einsum: nke, nf -> kef
            self.conv_w_grad += np.einsum('nke,nf->kef', emb_seq[:, i:i+self.K, :], grad_conv[:, i, :])
            # grad_emb_seq: for each n, k, e: sum_f grad_conv[n, i, f] * conv_w[k, e, f]
            # So grad_emb_seq[:, i:i+K, :] += grad_conv[:, i, :] @ conv_w[k, :, :].T summed over k
            # Vectorized: einsum: nf, kef -> nke
            grad_emb_seq[:, i:i+self.K, :] += np.einsum('nf,kef->nke', grad_conv[:, i, :], self.conv_w)

        # Embedding grad: aggregate by byte value
        self.emb_grad = np.zeros_like(self.emb)
        for v in range(256):
            mask = (x_bytes == v)
            if mask.any():
                self.emb_grad[v] = grad_emb_seq[mask].sum(axis=0)
        self.emb_grad += L2 * self.emb

    def update(self, lr, m, v, t):
        """Adam update for all parameters. m,v are dicts of (param_name -> (m, v))."""
        for name, param in [('emb', self.emb), ('conv_w', self.conv_w), ('conv_b', self.conv_b),
                            ('fc_w', self.fc_w), ('fc_b', self.fc_b)]:
            grad = getattr(self, f'{name}_grad')
            m[name] *= 0.9; m[name] += 0.1 * grad
            v[name] *= 0.999; v[name] += 0.001 * grad * grad
            m_hat = m[name] / (1 - 0.9 ** t)
            v_hat = v[name] / (1 - 0.999 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def get_params(self):
        return [self.emb, self.conv_w, self.conv_b, self.fc_w, self.fc_b]

    def set_params(self, params):
        self.emb, self.conv_w, self.conv_b, self.fc_w, self.fc_b = params

def evaluate(model, X, y):
    logits, _ = model.forward(X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_one(config, X_tr, y_tr, X_val, y_val, rng):
    d = X_tr.shape[1]
    E, K, F = config
    C = 2
    model = Conv1D(d, E, K, F, C, rng)
    # Adam state
    m = {n: np.zeros_like(p) for n, p in zip(['emb','conv_w','conv_b','fc_w','fc_b'], model.get_params())}
    v = {n: np.zeros_like(p) for n, p in zip(['emb','conv_w','conv_b','fc_w','fc_b'], model.get_params())}
    t = 0
    n_tr = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    best_val = 0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(xb)
            grad_logits = model.loss_grad(logits, yb)
            model.backward(xb, yb, cache, grad_logits)
            t += 1
            model.update(LR, m, v, t)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in model.get_params()]
    if best_params:
        model.set_params(best_params)
    return model, best_val

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for validation (tuning split)
    val_size = n // 5
    X_tr, y_tr = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_model = None
    best_val_acc = -1
    best_config = None

    for config in GRID:
        # Use a deterministic sub-seed for each config
        config_rng = np.random.default_rng(SEED + hash(config) % 2**32)
        model, val_acc = train_one(config, X_tr, y_tr, X_val, y_val, config_rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model
            best_config = config

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED + hash(best_config) % 2**32)
    best_model, _ = train_one(best_config, X, y, X_val, y_val, full_rng)  # X_val,y_val unused in train_one except for early stop; we just need final model
    # Actually train_one returns model trained on X_tr,y_tr with early stopping on X_val,y_val.
    # For final model, we should train on all data without early stopping (or with fixed epochs).
    # Let's just train on all data for the same number of epochs.
    # We'll re-run training on full data without validation.
    # Simpler: retrain on full data with a few epochs.
    model = Conv1D(d, *best_config, 2, full_rng)
    m = {n: np.zeros_like(p) for n, p in zip(['emb','conv_w','conv_b','fc_w','fc_b'], model.get_params())}
    v = {n: np.zeros_like(p) for n, p in zip(['emb','conv_w','conv_b','fc_w','fc_b'], model.get_params())}
    t = 0
    n_full = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for ep in range(epochs):
        order = full_rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = model.forward(xb)
            grad_logits = model.loss_grad(logits, yb)
            model.backward(xb, yb, cache, grad_logits)
            t += 1
            model.update(LR, m, v, t)

    # Export weights
    E, K, F = best_config
    C = 2
    magic = 0x434F4E56  # 'CONV'
    emb, conv_w, conv_b, fc_w, fc_b = model.get_params()
    # Flatten in order: emb (256*E), conv_w (K*E*F), conv_b (F), fc_w (F*C), fc_b (C)
    header = struct.pack("<5i", magic, d, E, K, F, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN with byte embedding, Conv1D, ReLU, GlobalAvgPool, Linear.
 * Weight file format: magic 0x434F4E56, int32 d,E,K,F,C; float32 arrays in order.
 * Input record: d bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d < K) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (256L * E + (long)K * E * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)K * E * F;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(emb_seq + (long)j * E, e, E * sizeof(float));
        }

        // Conv1D + ReLU
        int out_len = d - K + 1;
        for (int p = 0; p < out_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb_seq + (long)(p + kk) * E;
                    const float *w = conv_w + ((long)kk * E + 0) * F + f; // [K, E, F] layout: kk*E*F + e*F + f
                    for (int e = 0; e < E; e++) {
                        sum += e[e] * w[e * F];
                    }
                }
                conv_out[(long)p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < out_len; p++) sum += conv_out[(long)p * F + f];
            pooled[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```