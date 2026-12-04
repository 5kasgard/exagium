```hypothesis
Family: label-cnn, a tiny 1D convolutional network with multiple kernel sizes (3,5,7) over learned byte embeddings.
Why: Character-level language modeling benefits from capturing local n-gram patterns of varying lengths; CNNs do this with weight sharing and distributed representations, potentially surpassing count-based Kneser-Ney.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear.
```

```python
"""label-cnn: 1D CNN over byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embedding(256→E), conv1d kernels 3/5/7 (F filters each), global max-pool, linear to 65 classes.
Exported binary: magic 0x434E4E31, d, E, K, kernel_sizes[3], F, C;
float32 arrays: emb[256*E], conv_w[sum_k k*E*F], conv_b[K*F], fc_w[(K*F)*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding size
F = 32          # filters per kernel size
KERNEL_SIZES = (3, 5, 7)
K = len(KERNEL_SIZES)
SEED = 1
LR = 1e-3
BATCH = 128
EPOCHS = 60
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_weights(rng, d, C):
    # embedding
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    # conv weights and biases
    conv_w = []
    conv_b = []
    for k in KERNEL_SIZES:
        fan_in = k * E
        std = math.sqrt(2.0 / fan_in)  # He init for ReLU
        w = rng.normal(0, std, (k, E, F)).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_w.append(w)
        conv_b.append(b)
    # fully connected
    fc_in = K * F
    fc_w = rng.normal(0, math.sqrt(2.0 / fc_in), (fc_in, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return emb, conv_w, conv_b, fc_w, fc_b

def conv1d_maxpool(x, w, b):
    """x: (B, d, E), w: (k, E, F), b: (F,) -> (B, F) after max over valid positions."""
    B, d, E = x.shape
    k = w.shape[0]
    out_len = d - k + 1
    # im2col
    X_col = np.lib.stride_tricks.as_strided(
        x, shape=(B, out_len, k, E),
        strides=(x.strides[0], x.strides[1], x.strides[1], x.strides[2]),
        writeable=False
    ).reshape(B * out_len, k * E)
    W_row = w.reshape(k * E, F)
    out = X_col @ W_row + b  # (B*out_len, F)
    out = out.reshape(B, out_len, F)
    out = np.maximum(out, 0)  # ReLU
    return out.max(axis=1)    # (B, F)

def forward(emb, conv_ws, conv_bs, fc_w, fc_b, X_idx):
    """X_idx: (B, d) uint8 -> logits (B, C)"""
    B, d = X_idx.shape
    # embedding lookup
    x = emb[X_idx.reshape(-1)].reshape(B, d, E)
    # conv + maxpool for each kernel
    pooled = []
    for w, b in zip(conv_ws, conv_bs):
        pooled.append(conv1d_maxpool(x, w, b))
    h = np.concatenate(pooled, axis=1)  # (B, K*F)
    logits = h @ fc_w + fc_b
    return logits, h

def softmax_cross_entropy_grad(logits, y):
    """Return gradient wrt logits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def adam_step(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
        m_hat = m[i] / (1 - beta1 ** t)
        v_hat = v[i] / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    emb, conv_ws, conv_bs, fc_w, fc_b = init_weights(rng, d, C)

    params = [emb] + conv_ws + conv_bs + [fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h = forward(emb, conv_ws, conv_bs, fc_w, fc_b, Xb)
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            # backward
            g_fc_w = h.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_h = g_logits @ fc_w.T  # (B, K*F)
            # split g_h per kernel
            g_pooled = np.split(g_h, K, axis=1)
            g_conv_ws = []
            g_conv_bs = []
            for ki, (w, b) in enumerate(zip(conv_ws, conv_bs)):
                k = KERNEL_SIZES[ki]
                g_pool = g_pooled[ki]  # (B, F)
                # Need gradient through maxpool + ReLU
                # Recompute forward to get argmax positions
                x = emb[Xb.reshape(-1)].reshape(BATCH, d, E)
                out_len = d - k + 1
                X_col = np.lib.stride_tricks.as_strided(
                    x, shape=(BATCH, out_len, k, E),
                    strides=(x.strides[0], x.strides[1], x.strides[1], x.strides[2]),
                    writeable=False
                ).reshape(BATCH * out_len, k * E)
                W_row = w.reshape(k * E, F)
                pre = X_col @ W_row + b  # (B*out_len, F)
                pre = pre.reshape(BATCH, out_len, F)
                relu = np.maximum(pre, 0)
                # maxpool gradient: only max positions get gradient
                max_idx = relu.argmax(axis=1)  # (B, F)
                g_pre = np.zeros_like(relu)
                for bi in range(BATCH):
                    for fi in range(F):
                        g_pre[bi, max_idx[bi, fi], fi] = g_pool[bi, fi]
                g_pre[relu <= 0] = 0  # ReLU gradient
                # gradient wrt w and b
                g_pre_flat = g_pre.reshape(BATCH * out_len, F)
                g_w = X_col.T @ g_pre_flat + L2 * w.reshape(k * E, F)
                g_b = g_pre_flat.sum(axis=0)
                g_conv_ws.append(g_w.reshape(k, E, F))
                g_conv_bs.append(g_b)
                # gradient wrt embedding (accumulate later)
                # g_X_col = g_pre_flat @ W_row.T  # (B*out_len, k*E)
                # We'll accumulate embedding gradients separately for efficiency
            # Embedding gradient: accumulate from all kernels
            g_emb = np.zeros_like(emb)
            for ki, (w, b) in enumerate(zip(conv_ws, conv_bs)):
                k = KERNEL_SIZES[ki]
                g_pool = g_pooled[ki]
                x = emb[Xb.reshape(-1)].reshape(BATCH, d, E)
                out_len = d - k + 1
                X_col = np.lib.stride_tricks.as_strided(
                    x, shape=(BATCH, out_len, k, E),
                    strides=(x.strides[0], x.strides[1], x.strides[1], x.strides[2]),
                    writeable=False
                ).reshape(BATCH * out_len, k * E)
                W_row = w.reshape(k * E, F)
                pre = X_col @ W_row + b
                pre = pre.reshape(BATCH, out_len, F)
                relu = np.maximum(pre, 0)
                max_idx = relu.argmax(axis=1)
                g_pre = np.zeros_like(relu)
                for bi in range(BATCH):
                    for fi in range(F):
                        g_pre[bi, max_idx[bi, fi], fi] = g_pool[bi, fi]
                g_pre[relu <= 0] = 0
                g_pre_flat = g_pre.reshape(BATCH * out_len, F)
                g_X_col = g_pre_flat @ W_row.T  # (B*out_len, k*E)
                g_X_col = g_X_col.reshape(BATCH, out_len, k, E)
                # Scatter-add to embedding gradients
                # For each position in the original sequence, contributions from windows covering it
                # We'll loop over window positions
                for bi in range(BATCH):
                    for pi in range(out_len):
                        for ki2 in range(k):
                            byte_idx = Xb[bi, pi + ki2]
                            g_emb[byte_idx] += g_X_col[bi, pi, ki2]
            grads = [g_emb] + g_conv_ws + g_conv_bs + [g_fc_w, g_fc_b]
            t += 1
            adam_step(params, grads, m, v, t, LR)

    # Pack weights
    # magic, d, E, K, kernel_sizes[3], F, C
    header = struct.pack("<7i", 0x434E4E31, d, E, K, *KERNEL_SIZES, F, C)
    # flatten arrays in order
    flat = []
    flat.append(emb.ravel())
    for w in conv_ws:
        flat.append(w.ravel())
    for b in conv_bs:
        flat.append(b.ravel())
    flat.append(fc_w.ravel())
    flat.append(fc_b.ravel())
    body = np.concatenate(flat).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: see train.py header.
 * C11, libc+libm only, no external deps. */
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
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3];
    int ks[3] = {hd[4], hd[5], hd[6]};
    int F = hd[7], C = hd[8];
    if (d != 16 || C < 1 || C > 256 || K != 3) { fprintf(stderr, "bad header values\n"); return 3; }
    // Expected weight count
    long expected = 28; // 7 ints header
    expected += 256L * E;                 // emb
    for (int i=0;i<K;i++) expected += (long)ks[i] * E * F; // conv_w
    expected += (long)K * F;              // conv_b
    expected += (long)K * F * C;          // fc_w
    expected += C;                        // fc_b
    expected *= 4; // float32 bytes
    expected += 28; // header bytes
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float*)(hd + 7); // after header ints
    const float *emb = p; p += 256L * E;
    const float *conv_w[3], *conv_b[3];
    for (int i=0;i<K;i++) {
        conv_w[i] = p; p += (long)ks[i] * E * F;
        conv_b[i] = p; p += F;
    }
    const float *fc_w = p; p += (long)K * F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Buffers
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d) * F * sizeof(float)); // max possible out_len * F
    float *pooled = malloc(K * F * sizeof(float));
    float *fc_in = malloc(K * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i=0;i<N;i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int j=0;j<d;j++) {
            const float *e = emb + (size_t)xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // Convolutions
        int fc_idx = 0;
        for (int ki=0; ki<K; ki++) {
            int kw = ks[ki];
            int out_len = d - kw + 1;
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            // For each output position
            for (int p=0; p<out_len; p++) {
                for (int f=0; f<F; f++) {
                    float sum = b[f];
                    for (int u=0; u<kw; u++) {
                        const float *xu = x_emb + (p+u) * E;
                        const float *wu = w + (u * E + f); // w[kw][E][F] -> (u, :, f)
                        // dot product
                        for (int c=0; c<E; c++) sum += xu[c] * wu[c * F];
                    }
                    // ReLU
                    conv_out[p * F + f] = sum > 0 ? sum : 0;
                }
            }
            // Max pool over out_len
            for (int f=0; f<F; f++) {
                float maxv = conv_out[f];
                for (int p=1; p<out_len; p++) {
                    float v = conv_out[p * F + f];
                    if (v > maxv) maxv = v;
                }
                pooled[fc_idx++] = maxv;
            }
        }
        // Fully connected
        for (int c=0;c<C;c++) {
            float sum = fc_b[c];
            for (int j=0;j<K*F;j++) sum += pooled[j] * fc_w[(size_t)j * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c=1;c<C;c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```