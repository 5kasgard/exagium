```hypothesis
Family: label-cnn, a 1D CNN with character embeddings for next-byte prediction.
Why: CNNs efficiently capture local n-gram structure and hierarchical features; three layers of kernel 5 cover the full 16-byte context. Embeddings mitigate sparsity vs one-hot. This architecture is distinct from existing linear/MLP/GBDT/n-gram families.
Failure indicator: dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 20k instructions/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMB_DIM = 16
FILTER_COUNTS = [16, 32, 64]
LEARNING_RATES = [0.001, 0.003, 0.01]
KERNEL_SIZE = 5
NUM_LAYERS = 3
BATCH_SIZE = 64
MAX_EPOCHS_TUNE = 5
MAX_EPOCHS_FULL = 20
L2 = 1e-4

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_loss(logits, y):
    p = softmax(logits)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def conv1d_forward(x, w, b, padding):
    N, C_in, L = x.shape
    C_out, _, K = w.shape
    out_L = L + 2*padding - K + 1
    out = np.zeros((N, C_out, out_L), dtype=np.float32)
    for n in range(N):
        for c_out in range(C_out):
            for pos in range(out_L):
                val = b[c_out]
                for c_in in range(C_in):
                    for k in range(K):
                        idx = pos + k - padding
                        if 0 <= idx < L:
                            val += x[n, c_in, idx] * w[c_out, c_in, k]
                out[n, c_out, pos] = val
    return out

def relu_forward(x):
    return np.maximum(x, 0)

def global_avg_pool_forward(x):
    return x.mean(axis=2)

def dense_forward(x, w, b):
    return x @ w.T + b

def conv1d_backward(dout, x, w, padding):
    N, C_in, L = x.shape
    C_out, _, K = w.shape
    out_L = dout.shape[2]
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(C_out, dtype=np.float32)
    for n in range(N):
        for c_out in range(C_out):
            for pos in range(out_L):
                grad = dout[n, c_out, pos]
                db[c_out] += grad
                for c_in in range(C_in):
                    for k in range(K):
                        idx = pos + k - padding
                        if 0 <= idx < L:
                            dx[n, c_in, idx] += grad * w[c_out, c_in, k]
                            dw[c_out, c_in, k] += grad * x[n, c_in, idx]
    return dx, dw, db

def relu_backward(dout, x):
    return dout * (x > 0)

def global_avg_pool_backward(dout, x):
    N, C, L = x.shape
    dx = np.zeros_like(x)
    for n in range(N):
        for c in range(C):
            dx[n, c, :] = dout[n, c] / L
    return dx

def dense_backward(dout, x, w):
    dx = dout @ w
    dw = dout.T @ x
    db = dout.sum(axis=0)
    return dx, dw, db

def initialize_params(E, F, C, K, num_layers, rng):
    params = {}
    params['emb'] = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
    in_ch = E
    for l in range(num_layers):
        params[f'conv{l}_w'] = rng.uniform(-0.1, 0.1, (F, in_ch, K)).astype(np.float32)
        params[f'conv{l}_b'] = np.zeros(F, dtype=np.float32)
        in_ch = F
    params['dense_w'] = rng.uniform(-0.1, 0.1, (C, F)).astype(np.float32)
    params['dense_b'] = np.zeros(C, dtype=np.float32)
    return params

def forward(params, X):
    N = X.shape[0]
    emb = params['emb'][X]  # (N, 16, E)
    x = emb.transpose(0, 2, 1)  # (N, E, 16)
    acts = {'emb': emb, 'x0': x}
    for l in range(NUM_LAYERS):
        w = params[f'conv{l}_w']
        b = params[f'conv{l}_b']
        x = conv1d_forward(x, w, b, padding=2)
        acts[f'conv{l}_pre'] = x
        x = relu_forward(x)
        acts[f'conv{l}'] = x
    x = global_avg_pool_forward(x)
    acts['pool'] = x
    logits = dense_forward(x, params['dense_w'], params['dense_b'])
    return logits, acts

def backward(params, acts, X, y, logits):
    N = y.shape[0]
    C = params['dense_w'].shape[0]
    p = softmax(logits)
    p[np.arange(N), y] -= 1
    p /= N
    dx, dw, db = dense_backward(p, acts['pool'], params['dense_w'])
    grads = {'dense_w': dw, 'dense_b': db}
    dx = global_avg_pool_backward(dx, acts[f'conv{NUM_LAYERS-1}'])
    for l in reversed(range(NUM_LAYERS)):
        dx = relu_backward(dx, acts[f'conv{l}_pre'])
        x_in = acts['x0'] if l == 0 else acts[f'conv{l-1}']
        dx, dw, db = conv1d_backward(dx, x_in, params[f'conv{l}_w'], padding=2)
        grads[f'conv{l}_w'] = dw
        grads[f'conv{l}_b'] = db
    d_emb = dx.transpose(0, 2, 1)
    grad_emb = np.zeros_like(params['emb'])
    for n in range(N):
        for pos in range(16):
            idx = X[n, pos]
            grad_emb[idx] += d_emb[n, pos]
    grads['emb'] = grad_emb
    return grads

def train_epoch(params, X, y, lr, l2, batch_size, rng, adam_state, t):
    N = X.shape[0]
    order = rng.permutation(N)
    total_loss = 0
    for s in range(0, N, batch_size):
        idx = order[s:s+batch_size]
        xb, yb = X[idx], y[idx]
        logits, acts = forward(params, xb)
        loss = cross_entropy_loss(logits, yb)
        total_loss += loss * len(yb)
        grads = backward(params, acts, xb, yb, logits)
        for key in params:
            g = grads[key] + l2 * params[key]
            m, v = adam_state[key]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            t += 1
    return total_loss / N, t

def evaluate(params, X, y):
    logits, _ = forward(params, X)
    return accuracy(logits, y), cross_entropy_loss(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_rec = records(sys.argv[2])
    y_rec = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_rec), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_rec], dtype=np.int64)
    N = X.shape[0]
    split = int(0.8 * N)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_val_acc = -1
    best_params = None
    best_config = None

    for F in FILTER_COUNTS:
        for lr in LEARNING_RATES:
            params = initialize_params(EMB_DIM, F, C, KERNEL_SIZE, NUM_LAYERS, rng)
            adam_state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
            t = 1
            for _ in range(MAX_EPOCHS_TUNE):
                _, t = train_epoch(params, X_train, y_train, lr, L2, BATCH_SIZE, rng, adam_state, t)
            val_acc, _ = evaluate(params, X_val, y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_config = (F, lr)
                best_params = {k: v.copy() for k, v in params.items()}

    print(f"Best config: F={best_config[0]}, lr={best_config[1]}, val_acc={best_val_acc:.4f}")

    F, lr = best_config
    params = initialize_params(EMB_DIM, F, C, KERNEL_SIZE, NUM_LAYERS, rng)
    adam_state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 1
    for epoch in range(MAX_EPOCHS_FULL):
        loss, t = train_epoch(params, X, y, lr, L2, BATCH_SIZE, rng, adam_state, t)
        if epoch % 5 == 0:
            acc, _ = evaluate(params, X, y)
            print(f"Epoch {epoch}, train loss={loss:.4f}, acc={acc:.4f}")

    magic = 0x434E4E31
    out = struct.pack("<7i", magic, d, EMB_DIM, F, KERNEL_SIZE, NUM_LAYERS, C)
    out += params['emb'].astype("<f4").tobytes()
    for l in range(NUM_LAYERS):
        out += params[f'conv{l}_w'].astype("<f4").tobytes()
        out += params[f'conv{l}_b'].astype("<f4").tobytes()
    out += params['dense_w'].astype("<f4").tobytes()
    out += params['dense_b'].astype("<f4").tobytes()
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

static inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], L = hd[5], C = hd[6];

    long expected = 28;
    expected += 256L * E * sizeof(float);
    int in_ch = E;
    for (int l = 0; l < L; l++) {
        expected += (long)F * in_ch * K * sizeof(float);
        expected += F * sizeof(float);
        in_ch = F;
    }
    expected += (long)C * F * sizeof(float);
    expected += C * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 28);
    float *emb = ptr; ptr += 256 * E;
    float *conv_w[L], *conv_b[L];
    for (int l = 0; l < L; l++) {
        conv_w[l] = ptr; ptr += F * in_ch * K;
        conv_b[l] = ptr; ptr += F;
        in_ch = F;
    }
    float *dense_w = ptr; ptr += C * F;
    float *dense_b = ptr; ptr += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_out = malloc(16 * E * sizeof(float));
    float *buf1 = malloc(16 * F * sizeof(float));
    float *buf2 = malloc(16 * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < 16; p++) {
            unsigned char idx = xi[p];
            float *emb_row = emb + idx * E;
            float *out_row = emb_out + p * E;
            for (int e = 0; e < E; e++) out_row[e] = emb_row[e];
        }

        float *input = emb_out;
        float *output = buf1;
        in_ch = E;
        for (int l = 0; l < L; l++) {
            for (int f = 0; f < F; f++) {
                for (int p = 0; p < 16; p++) {
                    float val = conv_b[l][f];
                    for (int c = 0; c < in_ch; c++) {
                        for (int kk = 0; kk < K; kk++) {
                            int idx = p + kk - 2;
                            if (idx >= 0 && idx < 16) {
                                val += input[c * 16 + idx] * conv_w[l][(f * in_ch + c) * K + kk];
                            }
                        }
                    }
                    output[f * 16 + p] = relu(val);
                }
            }
            float *tmp = input;
            input = output;
            output = (output == buf1) ? buf2 : buf1;
            in_ch = F;
        }

        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 16; p++) sum += input[f * 16 + p];
            pool_out[f] = sum / 16.0f;
        }

        for (int c = 0; c < C; c++) {
            float val = dense_b[c];
            for (int f = 0; f < F; f++) val += pool_out[f] * dense_w[c * F + f];
            logits[c] = val;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(emb_out);
    free(buf1);
    free(buf2);
    free(pool_out);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```