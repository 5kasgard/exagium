```hypothesis
Family: label-conv1d (tiny 1D CNN with global average pooling).  
Why: Anomalies are temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture. A 1-layer CNN with kernel 5 learns local filters for edges, steps, and period changes; global pooling makes it position-invariant and extremely compact (~1 KB weights).  
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear, the family is not justified.
```

```python
"""label-conv1d: 1D CNN (1 conv layer, global avg pool, linear) for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single-thread, stdlib+numpy only.
Weights format: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys
import numpy as np

SEED = 12345
F, K = 16, 5          # filters, kernel size
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 64, 50, 5
VAL_FRAC = 0.2        # last 20% of train.in for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, w, b):  # x: (N, d), w: (F, K), b: (F,) -> (N, d, F)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    out = np.zeros((N, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k+d] * w[f, k]
        out[:, :, f] += b[f]
    return np.maximum(out, 0)  # ReLU

def global_avg_pool(h):  # h: (N, d, F) -> (N, F)
    return h.mean(axis=1)

def linear_forward(x, w, b):  # x: (N, F), w: (F, C), b: (C,) -> (N, C)
    return x @ w + b

def softmax_cross_entropy_grad(logits, y):  # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # dL/dlogits

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    assert n == 4000 and d == 64 and C == 2

    # Per-position z-score on full train set (used for both val and final)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = normalize(X_bytes.astype(np.float32), mean, std)

    # Split: last 20% for validation (file order)
    val_start = int(n * (1 - VAL_FRAC))
    X_tr, X_val = X[:val_start], X[val_start:]
    y_tr, y_val = y[:val_start], y[val_start:]

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier for fc
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        h = conv1d_forward(Xb, conv_w, conv_b)
        p = global_avg_pool(h)
        logits = linear_forward(p, fc_w, fc_b)
        return h, p, logits

    def backward(Xb, h, p, dlogits):
        # dlogits: (B, C)
        dfc_w = p.T @ dlogits
        dfc_b = dlogits.sum(axis=0)
        dp = dlogits @ fc_w.T  # (B, F)
        dh = dp[:, None, :] / Xb.shape[1]  # (B, 1, F) broadcast over d
        dh[h <= 0] = 0.0  # ReLU grad
        # conv grad
        pad = K // 2
        xp = np.pad(Xb, ((0,0),(pad,pad)), mode='constant')
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        for f in range(F):
            for k in range(K):
                dconv_w[f, k] = (xp[:, k:k+Xb.shape[1]] * dh[:, :, f]).sum(axis=0).sum()
            dconv_b[f] = dh[:, :, f].sum()
        return [dconv_w, dconv_b, dfc_w, dfc_b]

    best_val_acc, best_epoch, best_params = -1, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            h, p, logits = forward(Xb)
            dlogits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(Xb, h, p, dlogits)
            t += 1
            for i, (p_arr, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p_arr -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        _, _, val_logits = forward(X_val)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # Retrain on full data for best_epoch epochs
    conv_w, conv_b, fc_w, fc_b = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            h, p, logits = forward(Xb)
            dlogits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(Xb, h, p, dlogits)
            t += 1
            for i, (p_arr, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p_arr -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic, d, C, F, K
    header = struct.pack("<5i", 0x434E4E31, d, C, F, K)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class index per record.
 * Weights: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 16 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```