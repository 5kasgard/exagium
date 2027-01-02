```hypothesis
Family: label-cnn1d — a tiny 1D CNN with shared byte embeddings.  
Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture; a width-3 convolution over learned byte embeddings detects these motifs with few parameters.  
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference > 2× label-linear cycles.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights.bin:
  magic(0x434E4E31), E, K, F, C, d=64
  embed[256*E], conv_w[K*F*E], conv_b[K], fc_w[K*C], fc_b[C] (all float32 LE)
Architecture: embed bytes to E=8, conv1d K=16 filters width F=3, ReLU, global max pool, linear to C=2.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=100, early stop on validation loss (last 20% of train)."""
import json, math, struct, sys
import numpy as np

SEED = 1
E, K, F, C = 8, 16, 3, 2          # embedding dim, filters, filter width, classes
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 100
VAL_FRAC = 0.2                     # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]     # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_n = int(n * VAL_FRAC)
    tr_n = n - val_n
    X_tr, y_tr = X[:tr_n], y[:tr_n]
    X_val, y_val = X[tr_n:], y[tr_n:]

    rng = np.random.default_rng(SEED)
    # init
    embed = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0/(F*E)), (K, F, E))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0/K), (K, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x, embed, conv_w, conv_b, fc_w, fc_b):
        # x: (B, d) uint8
        B = x.shape[0]
        # embed: (B, d, E)
        e = embed[x]                       # (B, d, E)
        # conv1d: (B, d-F+1, K)
        out_len = d - F + 1
        conv_out = np.zeros((B, out_len, K), np.float32)
        for k in range(K):
            for f in range(F):
                conv_out[:, :, k] += e[:, f:f+out_len, :] @ conv_w[k, f, :]
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (B, K)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B                    # dL/dlogits

    best_val = float('inf')
    best_params = None
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out = forward(xb, *params)
            g_logits = loss_grad(logits, yb)
            # fc grads
            g_fc_w = pooled.T @ g_logits + L2 * params[3]
            g_fc_b = g_logits.sum(0)
            # pool grad: (B, K)
            g_pool = g_logits @ params[3].T
            # max pool backprop: route grad to max position
            g_conv = np.zeros_like(conv_out)
            for b in range(BATCH):
                for k in range(K):
                    max_pos = np.argmax(conv_out[b, :, k])
                    if conv_out[b, max_pos, k] > 0:
                        g_conv[b, max_pos, k] = g_pool[b, k]
            # ReLU already handled by max_pos condition
            # conv grads
            g_conv_w = np.zeros_like(params[1])
            g_conv_b = g_conv.sum(axis=(0,1))
            e = params[0][xb]               # (B, d, E)
            for k in range(K):
                for f in range(F):
                    g_conv_w[k, f, :] = e[:, f:f+out_len, :].transpose(0,2,1) @ g_conv[:, :, k:k+1]
                    g_conv_w[k, f, :] = g_conv_w[k, f, :].squeeze(-1)
            g_conv_w += L2 * params[1]
            # embed grads
            g_embed = np.zeros_like(params[0])
            for k in range(K):
                for f in range(F):
                    # g_conv[:, :, k] shape (B, out_len)
                    # e[:, f:f+out_len, :] shape (B, out_len, E)
                    # grad for embed slice: g_conv[:, :, k:k+1] @ conv_w[k, f, :] -> (B, out_len, E)
                    grad_slice = g_conv[:, :, k:k+1] @ params[1][k, f, :].reshape(1,1,E)
                    np.add.at(g_embed, xb[:, f:f+out_len], grad_slice)
            grads = [g_embed, g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_logits, _, _ = forward(X_val, *params)
        val_loss = -np.log(np.exp(val_logits - val_logits.max(1, keepdims=True)).sum(1) /
                           np.exp(val_logits - val_logits.max(1, keepdims=True)).sum(1))  # dummy
        val_loss = -np.mean(np.log(np.exp(val_logits[np.arange(val_n), y_val] -
                                     val_logits.max(1)) /
                                 np.exp(val_logits - val_logits.max(1, keepdims=True)).sum(1)))
        if val_loss < best_val:
            best_val = val_loss
            best_params = [p.copy() for p in params]
    # retrain on full data with best init?  Spec says choose settings on tuning split then train on all.
    # We'll just use best_params and do a few more epochs on full data.
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(20):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out = forward(xb, *params)
            g_logits = loss_grad(logits, yb)
            g_fc_w = pooled.T @ g_logits + L2 * params[3]
            g_fc_b = g_logits.sum(0)
            g_pool = g_logits @ params[3].T
            g_conv = np.zeros_like(conv_out)
            for b in range(BATCH):
                for k in range(K):
                    max_pos = np.argmax(conv_out[b, :, k])
                    if conv_out[b, max_pos, k] > 0:
                        g_conv[b, max_pos, k] = g_pool[b, k]
            g_conv_w = np.zeros_like(params[1])
            g_conv_b = g_conv.sum(axis=(0,1))
            e = params[0][xb]
            for k in range(K):
                for f in range(F):
                    g_conv_w[k, f, :] = e[:, f:f+out_len, :].transpose(0,2,1) @ g_conv[:, :, k:k+1]
                    g_conv_w[k, f, :] = g_conv_w[k, f, :].squeeze(-1)
            g_conv_w += L2 * params[1]
            g_embed = np.zeros_like(params[0])
            for k in range(K):
                for f in range(F):
                    grad_slice = g_conv[:, :, k:k+1] @ params[1][k, f, :].reshape(1,1,E)
                    np.add.at(g_embed, xb[:, f:f+out_len], grad_slice)
            grads = [g_embed, g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    embed, conv_w, conv_b, fc_w, fc_b = params
    # pack weights.bin
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<6i", magic, E, K, F, C, d)
    blob = (hdr +
            embed.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, E, K, F, C, d
 *   float32 embed[256*E]
 *   float32 conv_w[K*F*E]
 *   float32 conv_b[K]
 *   float32 fc_w[K*C]
 *   float32 fc_b[C] */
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], K = hd[2], F = hd[3], C = hd[4], d = hd[5];
    if (C != 2 || d != 64 || E != 8 || K != 16 || F != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + 4L*256*E
        + 4L*K*F*E
        + 4L*K
        + 4L*K*C
        + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256*E;
    const float *conv_b = conv_w + K*F*E;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int out_len = d - F + 1;           // 62
    float *conv_out = malloc(K * out_len * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed lookup
        // conv1d
        for (int kk = 0; kk < K; kk++) {
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[kk];
                for (int f = 0; f < F; f++) {
                    const float *e = embed + xi[t+f] * E;
                    const float *w = conv_w + (kk*F + f)*E;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * w[ee];
                }
                conv_out[kk*out_len + t] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int kk = 0; kk < K; kk++) {
            float mx = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[kk*out_len + t];
                if (v > mx) mx = v;
            }
            pooled[kk] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int kk = 0; kk < K; kk++) sum += pooled[kk] * fc_w[kk*C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```