```hypothesis
Family: anocnn (tiny 1D CNN with global average pooling). The 64-sample quantized sinusoids have local (spike), global (level shift) and structural (frequency) anomalies that a few small convolutional filters can detect better than per-position linear weights. Global pooling summarizes time-invariant features. If dev accuracy does not exceed label-linear (0.9695) or inference cost exceeds ~10k instructions/item, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 50
VAL_SPLIT = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def zscore_per_pos(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu.astype(np.float32), (1.0/sd).astype(np.float32)

def conv1d_forward(x, W, b):  # x: (N, L), W: (F, K), b: (F,) -> (N, L, F)
    N, L = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((N, L, F), np.float32)
    for f in range(F):
        for i in range(L):
            out[:, i, f] = x_pad[:, i:i+K] @ W[f] + b[f]
    return out

def conv1d_backward(x, grad_out, W):  # grad_out: (N, L, F) -> grad_W (F,K), grad_b (F,), grad_x (N,L)
    N, L = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, np.float32)
    grad_x_pad = np.zeros_like(x_pad)
    for f in range(F):
        for i in range(L):
            window = x_pad[:, i:i+K]
            g = grad_out[:, i, f:i+1]  # (N,1)
            grad_W[f] += (window.T @ g).ravel()
            grad_b[f] += g.sum()
            grad_x_pad[:, i:i+K] += g @ W[f:f+1].T
    grad_x = grad_x_pad[:, pad:pad+L]
    return grad_W, grad_b, grad_x

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32)

def train_model(X, y, F, K, epochs, rng):
    N, L = X.shape
    C = 2
    W_conv = (rng.uniform(-1,1,(F,K)) * math.sqrt(6.0/(K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1,1,(F,C)) * math.sqrt(6.0/F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            # forward
            h = conv1d_forward(x, W_conv, b_conv)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=1)  # (B, F)
            logits = pool @ W_lin + b_lin
            loss, grad_logits = softmax_cross_entropy(logits, yy)
            # backward
            grad_pool = grad_logits @ W_lin.T  # (B, F)
            grad_h_relu = grad_pool[:, None, :] / L  # (B, 1, F) broadcast to (B, L, F)
            grad_h = grad_h_relu * (h > 0)
            grad_W_conv, grad_b_conv, grad_x = conv1d_backward(x, grad_h, W_conv)
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_acc(X, y, params):
    W_conv, b_conv, W_lin, b_lin = params
    h = conv1d_forward(X, W_conv, b_conv)
    h_relu = np.maximum(h, 0)
    pool = h_relu.mean(axis=1)
    logits = pool @ W_lin + b_lin
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    d = card["input"]["bytes"]
    assert d == 64

    # per-position z-score on all training data
    X_norm, mu, inv_sd = zscore_per_pos(X_raw.astype(np.float64))
    X_norm = X_norm.astype(np.float32)

    n = len(y)
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    X_tr, y_tr = X_norm[:train_n], y[:train_n]
    X_val, y_val = X_norm[train_n:], y[train_n:]

    # grid search on validation
    best_acc, best_params, best_cfg = -1, None, None
    rng = np.random.default_rng(SEED)
    for F in (4, 8, 16):
        for K in (3, 5, 7):
            if K > d: continue
            for epochs in (20, 30, 40):
                params = train_model(X_tr, y_tr, F, K, epochs, rng)
                acc = eval_acc(X_val, y_val, params)
                if acc > best_acc:
                    best_acc, best_params, best_cfg = acc, params, (F, K, epochs)
    print(f"Best val acc {best_acc:.4f} with F={best_cfg[0]} K={best_cfg[1]} epochs={best_cfg[2]}", file=sys.stderr)

    # retrain on all data
    final_params = train_model(X_norm, y, *best_cfg, np.random.default_rng(SEED))
    W_conv, b_conv, W_lin, b_lin = final_params
    F, K = W_conv.shape
    C = 2

    # write weights
    magic = 0x414E4F43  # "ANOC"
    header = struct.pack("<5i", magic, d, F, K, C)
    body = bytearray()
    body += mu.tobytes()
    body += inv_sd.tobytes()
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_lin.astype("<f4").tobytes()
    body += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + F*4 + (size_t)F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *inv_sd = mu + d;
    const float *W_conv = inv_sd + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc((size_t)d * F * sizeof(float));
    float *pool = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and conv
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (size_t)f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    float xv = (idx >= 0 && idx < d) ? (xi[idx] * inv_sd[idx] + mu[idx] * 0.0f) : 0.0f;
                    /* xi[idx] is uint8, but we need normalized value: (xi[idx] - mu[idx]) * inv_sd[idx] */
                    /* Wait: we stored mu and inv_sd. Normalized = (x - mu) * inv_sd. */
                    if (idx >= 0 && idx < d) {
                        xv = (xi[idx] - mu[idx]) * inv_sd[idx];
                    } else {
                        xv = 0.0f;
                    }
                    acc += xv * wf[kk];
                }
                h[(size_t)t * F + f] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += h[(size_t)t * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_lin[(size_t)f * C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```