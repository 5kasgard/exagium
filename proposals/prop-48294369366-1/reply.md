```hypothesis
Family: label-charconv (character-level CNN with multi-kernel max-pooling).
Why: Tinyshakespeare has strong local character patterns (n-grams) but also benefits from positional invariance. A 1D CNN with kernels 3,5,7 captures variable-length n-grams, max-pooling gives fixed-size representation, and a final linear layer predicts the next char. It is faster than label-kn (no dynamic programming) and more expressive than label-linear.
Failure sign: Dev accuracy ≤ 0.40 or Ir/item > 50000 (slower than label-linear).
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
EMB_DIM = 16
KERNELS = [3, 5, 7]
N_FILTERS = 16  # per kernel

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs.astype(np.float32) / len(y)

def im2col(x, kernel, pad):
    # x: (B, L, C) -> (B, L, kernel, C) with padding
    B, L, C = x.shape
    x_pad = np.pad(x, ((0,0), (pad,pad), (0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (kernel, C), axis=(1,2))
    # cols shape: (B, L, kernel, C) -> (B, L, kernel*C)
    return cols.reshape(B, L, kernel * C)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X_bytes.shape
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = {}
    conv_b = {}
    for k in KERNELS:
        fan_in = k * EMB_DIM
        conv_w[k] = (rng.uniform(-1, 1, (N_FILTERS, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        conv_b[k] = np.zeros(N_FILTERS, np.float32)
    # linear layer: input dim = len(KERNELS) * N_FILTERS
    lin_in = len(KERNELS) * N_FILTERS
    W_out = (rng.uniform(-1, 1, (lin_in, C)) * math.sqrt(6.0 / lin_in)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb] + [conv_w[k] for k in KERNELS] + [conv_b[k] for k in KERNELS] + [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / N))):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]  # (B, L)
            yy = y[idx]

            # forward
            # embedding
            x = emb[xb]  # (B, L, EMB_DIM)
            pool_outs = []
            # cache for backward
            caches = []
            for k in KERNELS:
                pad = k // 2
                cols = im2col(x, k, pad)  # (B, L, k*EMB_DIM)
                # conv: (B, L, k*EMB_DIM) @ (k*EMB_DIM, N_FILTERS) -> (B, L, N_FILTERS)
                conv_out = cols @ conv_w[k].T + conv_b[k]  # (B, L, N_FILTERS)
                relu_out = np.maximum(conv_out, 0)
                # max pool over L
                pool_out = relu_out.max(axis=1)  # (B, N_FILTERS)
                pool_outs.append(pool_out)
                caches.append((x, cols, conv_out, relu_out))
            h = np.concatenate(pool_outs, axis=1)  # (B, lin_in)
            logits = h @ W_out + b_out  # (B, C)

            # loss gradient
            g = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            # backward
            grad_W_out = h.T @ g
            grad_b_out = g.sum(axis=0)
            grad_h = g @ W_out.T  # (B, lin_in)

            grad_conv_w = {}
            grad_conv_b = {}
            grad_emb = np.zeros_like(emb)

            offset = 0
            for ki, k in enumerate(KERNELS):
                pad = k // 2
                x_cached, cols, conv_out, relu_out = caches[ki]
                B, L, _ = conv_out.shape
                # slice grad_h for this kernel
                grad_pool = grad_h[:, offset:offset+N_FILTERS]  # (B, N_FILTERS)
                offset += N_FILTERS

                # max pool backward: grad only flows to max positions
                max_indices = np.argmax(relu_out, axis=1)  # (B, N_FILTERS)
                grad_relu = np.zeros_like(relu_out)
                grad_relu[np.arange(B)[:,None], max_indices, np.arange(N_FILTERS)] = grad_pool

                # ReLU backward
                grad_conv = grad_relu * (conv_out > 0)

                # conv backward
                grad_conv_w[k] = grad_conv.transpose(0,2,1).reshape(B, N_FILTERS, -1).transpose(1,0,2).sum(axis=1)  # (N_FILTERS, k*EMB_DIM)
                # Actually easier: cols shape (B, L, k*EMB_DIM), grad_conv shape (B, L, N_FILTERS)
                # grad_conv_w[k] = cols.reshape(-1, k*EMB_DIM).T @ grad_conv.reshape(-1, N_FILTERS)
                cols_flat = cols.reshape(-1, k*EMB_DIM)
                grad_conv_flat = grad_conv.reshape(-1, N_FILTERS)
                grad_conv_w[k] = grad_conv_flat.T @ cols_flat  # (N_FILTERS, k*EMB_DIM)

                grad_conv_b[k] = grad_conv.sum(axis=(0,1))

                # gradient w.r.t cols
                grad_cols = grad_conv_flat @ conv_w[k]  # (B*L, k*EMB_DIM)
                grad_cols = grad_cols.reshape(B, L, k, EMB_DIM)

                # gradient w.r.t x (embedding output) via im2col backward (col2im)
                # We need to accumulate over the sliding windows
                # x shape (B, L, EMB_DIM)
                grad_x = np.zeros_like(x)
                for i in range(k):
                    grad_x[:, i:i+L, :] += grad_cols[:, :, i, :]
                # accumulate grad_emb
                # xb: (B, L)
                for b in range(B):
                    for l in range(L):
                        grad_emb[xb[b, l]] += grad_x[b, l]

            # Adam update
            grads = [grad_emb] + [grad_conv_w[k] for k in KERNELS] + [grad_conv_b[k] for k in KERNELS] + [grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr.astype(np.float32)
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2 regularization
                if p is not emb:  # no L2 on embedding
                    p -= LR * L2 * p

    # pack weights
    # magic 0x434E4331 ('CNC1')
    # layout: emb[256][EMB_DIM], for each kernel: conv_w[N_FILTERS][k*EMB_DIM], conv_b[N_FILTERS], W_out[lin_in][C], b_out[C]
    out = struct.pack("<4i", 0x434E4331, EMB_DIM, N_FILTERS, C)
    out += emb.astype("<f4").tobytes()
    for k in KERNELS:
        out += conv_w[k].astype("<f4").tobytes()
        out += conv_b[k].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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

#define MAX_KERNEL 7
#define MAX_FILTERS 16
#define EMB_DIM 16
#define N_KERNELS 3
static const int kernels[N_KERNELS] = {3, 5, 7};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4331) { fprintf(stderr, "bad weights\n"); return 3; }
    int emb_dim = hd[1], n_filters = hd[2], C = hd[3];
    if (emb_dim != EMB_DIM || n_filters != N_FILTERS || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += 256 * EMB_DIM;
    float conv_w[N_KERNELS][MAX_FILTERS][MAX_KERNEL * EMB_DIM];
    float conv_b[N_KERNELS][MAX_FILTERS];
    for (int ki = 0; ki < N_KERNELS; ki++) {
        int k = kernels[ki];
        for (int f = 0; f < n_filters; f++) {
            memcpy(conv_w[ki][f], p, k * EMB_DIM * sizeof(float));
            p += k * EMB_DIM;
        }
        for (int f = 0; f < n_filters; f++) conv_b[ki][f] = *p++;
    }
    int lin_in = N_KERNELS * n_filters;
    const float *W_out = p; p += lin_in * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(16 * EMB_DIM * sizeof(float));
    float conv_out[16][MAX_FILTERS];
    float relu_out[16][MAX_FILTERS];
    float pool_out[N_KERNELS * MAX_FILTERS];
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // embedding lookup
        for (int l = 0; l < 16; l++) {
            const float *e = emb + xi[l] * EMB_DIM;
            memcpy(emb_buf + l * EMB_DIM, e, EMB_DIM * sizeof(float));
        }

        // convolutions
        int pool_idx = 0;
        for (int ki = 0; ki < N_KERNELS; ki++) {
            int k = kernels[ki];
            int pad = k / 2;
            for (int f = 0; f < n_filters; f++) {
                for (int l = 0; l < 16; l++) {
                    float sum = conv_b[ki][f];
                    for (int kk = 0; kk < k; kk++) {
                        int pos_in = l + kk - pad;
                        if (pos_in >= 0 && pos_in < 16) {
                            const float *x_emb = emb_buf + pos_in * EMB_DIM;
                            const float *w = conv_w[ki][f] + kk * EMB_DIM;
                            for (int d = 0; d < EMB_DIM; d++) sum += x_emb[d] * w[d];
                        }
                    }
                    conv_out[l][f] = sum;
                    relu_out[l][f] = sum > 0 ? sum : 0;
                }
            }
            // max pool over l
            for (int f = 0; f < n_filters; f++) {
                float maxv = -1e30f;
                for (int l = 0; l < 16; l++) if (relu_out[l][f] > maxv) maxv = relu_out[l][f];
                pool_out[pool_idx++] = maxv;
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < lin_in; j++) sum += pool_out[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```