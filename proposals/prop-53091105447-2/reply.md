```hypothesis
Family: tconv (tiny 1D CNN with shared byte embedding). The 64-sample windows are quantized time series where anomalies (spike, level shift, frequency change) manifest as local temporal disruptions. A shared embedding + 1D convolution with global pooling captures translation-invariant anomaly signatures more effectively than position-wise linear models, while staying extremely lightweight (≈2.7K params). Expect >0.98 dev accuracy at <30k instructions/item. Failure sign: accuracy ≤ label-linear (≈0.969) or instructions >50k.
```

```python
"""tconv: tiny 1D CNN with shared byte embedding for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared embedding (256→E) → 1D conv (E→C, kernel=3, pad=1) → ReLU → global avg pool → FC (C→2).
Deterministic (seed=1), Adam (lr=3e-3, L2=1e-4), minibatch 64, epochs min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

E = 8        # embedding dim
C = 16       # conv output channels
K = 3        # kernel size
PAD = 1      # padding (keep length 64)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F43  # 'ANOC'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64
    num_classes = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (C, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(C, np.float32)
    fc_w = (rng.uniform(-1, 1, (num_classes, C)) * math.sqrt(6.0 / C)).astype(np.float32)
    fc_b = np.zeros(num_classes, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, 64) uint8
        B = xb.shape[0]
        # Embedding lookup
        x = emb[xb]                    # (B, 64, E)
        # Conv1D: (B, 64, E) -> (B, 64, C)
        # Pad time dimension
        x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
        # im2col style for small sizes
        col = np.lib.stride_tricks.sliding_window_view(x_pad, (K, E), axis=(1,2))  # (B, 64, K, E)
        col = col.reshape(B, 64, -1)   # (B, 64, K*E)
        w = conv_w.reshape(C, -1)      # (C, K*E)
        h = col @ w.T + conv_b         # (B, 64, C)
        h = np.maximum(h, 0)           # ReLU
        # Global average pool over time
        pooled = h.mean(axis=1)        # (B, C)
        # FC
        logits = pooled @ fc_w.T + fc_b  # (B, 2)
        return logits, (x, col, h, pooled)

    def loss_and_grad(logits, yb):
        B = logits.shape[0]
        # Softmax + cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        grad_logits = probs / B        # (B, 2)
        loss = -np.log(np.maximum(probs[np.arange(B), yb] + 1.0, 1e-12)).mean()  # not exactly, but ok
        # Actually compute loss properly
        log_probs = logits - np.log(exp_logits.sum(axis=1, keepdims=True))
        loss = -log_probs[np.arange(B), yb].mean()
        return loss, grad_logits

    def backward(grad_logits, cache):
        x, col, h, pooled = cache
        B = x.shape[0]
        # FC backward
        grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w   # (B, C)
        # Pool backward (avg over 64)
        grad_h = np.repeat(grad_pooled[:, None, :] / 64.0, 64, axis=1)  # (B, 64, C)
        # ReLU backward
        grad_h[h == 0] = 0
        # Conv backward
        # grad_conv_w: (C, K*E)
        grad_conv_w = grad_h.transpose(0,2,1).reshape(B*64, C).T @ col.reshape(B*64, -1)  # (C, K*E)
        grad_conv_w = grad_conv_w.reshape(C, K, E) + L2 * conv_w
        grad_conv_b = grad_h.sum(axis=(0,1))
        # col backward -> x_pad backward -> x backward -> emb backward
        grad_col = grad_h.reshape(B*64, C) @ conv_w.reshape(C, -1)  # (B*64, K*E)
        grad_col = grad_col.reshape(B, 64, K, E)
        # x_pad gradient
        grad_x_pad = np.zeros_like(np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant'))
        # Accumulate from sliding windows
        for t in range(64):
            grad_x_pad[:, t:t+K, :] += grad_col[:, t, :, :]
        grad_x = grad_x_pad[:, PAD:PAD+64, :]  # (B, 64, E)
        # Embedding gradient
        grad_emb = np.zeros_like(emb)
        # xb indices for this batch
        # We'll compute outside
        return grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b, grad_x

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb)
            loss, grad_logits = loss_and_grad(logits, yb)
            # Backward
            x, col, h, pooled = cache
            B = xb.shape[0]
            # FC
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w
            # Pool
            grad_h = np.repeat(grad_pooled[:, None, :] / 64.0, 64, axis=1)
            # ReLU
            grad_h[h == 0] = 0
            # Conv
            grad_conv_w = grad_h.transpose(0,2,1).reshape(B*64, C).T @ col.reshape(B*64, -1)
            grad_conv_w = grad_conv_w.reshape(C, K, E) + L2 * conv_w
            grad_conv_b = grad_h.sum(axis=(0,1))
            grad_col = grad_h.reshape(B*64, C) @ conv_w.reshape(C, -1)
            grad_col = grad_col.reshape(B, 64, K, E)
            grad_x_pad = np.zeros((B, 64 + 2*PAD, E), np.float32)
            for t_idx in range(64):
                grad_x_pad[:, t_idx:t_idx+K, :] += grad_col[:, t_idx, :, :]
            grad_x = grad_x_pad[:, PAD:PAD+64, :]  # (B, 64, E)
            # Embedding
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_x.reshape(-1, E))

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Header: magic, d, E, C, K, num_classes
    header = struct.pack("<6I", MAGIC, d, E, C, K, num_classes)
    # Data: emb[256*E], conv_w[C*K*E], conv_b[C], fc_w[num_classes*C], fc_b[num_classes]
    data = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
/* tconv inference: ./infer weights.bin in.rec N
 * 1D CNN with shared byte embedding, kernel=3, global avg pool, FC.
 * Weights format: magic(ANOC), d, E, C, K, classes; then float32 arrays:
 * emb[256*E], conv_w[C*K*E], conv_b[C], fc_w[classes*C], fc_b[classes]. */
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], K = hd[4], CL = hd[5];
    if (d != 64 || K != 3 || CL != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + C * K * E + C + CL * C + CL);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 24);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + C * K * E;
    const float *fc_w = conv_b + C;
    const float *fc_b = fc_w + CL * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * C * sizeof(float));
    float *pooled = malloc(C * sizeof(float));
    float *logits = malloc(CL * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            float *dst = x_emb + t * E;
            for (int j = 0; j < E; j++) dst[j] = e[j];
        }

        // Conv1D: kernel=3, pad=1, stride=1
        for (int t = 0; t < 64; t++) {
            for (int oc = 0; oc < C; oc++) {
                float sum = conv_b[oc];
                for (int kw = 0; kw < K; kw++) {
                    int tin = t + kw - 1; // pad=1
                    if (tin >= 0 && tin < 64) {
                        const float *xptr = x_emb + tin * E;
                        const float *wptr = conv_w + (oc * K + kw) * E;
                        for (int ic = 0; ic < E; ic++) {
                            sum += xptr[ic] * wptr[ic];
                        }
                    }
                }
                // ReLU
                conv_out[t * C + oc] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pool
        for (int oc = 0; oc < C; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += conv_out[t * C + oc];
            pooled[oc] = sum / 64.0f;
        }

        // FC
        for (int c = 0; c < CL; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < C; oc++) sum += pooled[oc] * fc_w[c * C + oc];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < CL; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```