```hypothesis
We propose a character-level CNN (label-cnn) that learns local n-gram features via weight-shared convolutions over byte embeddings. Unlike MLPs, CNNs capture translation-invariant patterns (e.g., common character sequences) with fewer parameters, enabling better generalization on the small tinyshakespeare dataset. The model uses an embedding layer (256→32), a single 1D convolutional layer (kernel=3, 64 filters, ReLU), global average pooling over the 16 positions, and a linear classifier (64→65). We expect it to beat Kneser-Ney (0.5157) because neural n-gram models learn distributed representations that smooth over unseen n-grams more effectively than count-based smoothing. If dev accuracy remains below 0.50, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
EMB_DIM = 32
CONV_FILTERS = 64
KERNEL_SIZE = 3
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0/(KERNEL_SIZE*EMB_DIM)), (KERNEL_SIZE, EMB_DIM, CONV_FILTERS))).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0/CONV_FILTERS), (CONV_FILTERS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-pad indices for convolution (valid padding with zero-padding on both sides)
    # We'll implement im2col manually each batch for simplicity.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            # Embedding lookup
            e = emb[x]                       # (B, d, E)
            # Pad for convolution: pad 1 on each side
            e_pad = np.pad(e, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
            # im2col: (B, d, KERNEL_SIZE, E)
            col = np.lib.stride_tricks.sliding_window_view(e_pad, (KERNEL_SIZE, EMB_DIM), axis=(1,2))
            col = col.reshape(B, d, KERNEL_SIZE * EMB_DIM)  # (B, d, K*E)
            # Convolution: (B, d, K*E) @ (K*E, F) -> (B, d, F)
            conv_out = col @ conv_w.reshape(KERNEL_SIZE*EMB_DIM, CONV_FILTERS) + conv_b
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=1)         # (B, F)
            logits = pool @ fc_w + fc_b       # (B, C)

            # Loss and gradient
            grad_logits = cross_entropy_grad(logits, yy)  # (B, C)

            # Backward
            # fc
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T  # (B, F)

            # pool (mean over d)
            grad_relu = grad_pool[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)

            # relu
            grad_conv_out = grad_relu * (conv_out > 0)

            # conv
            grad_conv_w = col.transpose(0,2,1) @ grad_conv_out  # (B, K*E, d) @ (B, d, F) -> (B, K*E, F)
            grad_conv_w = grad_conv_w.sum(axis=0) + L2 * conv_w.reshape(KERNEL_SIZE*EMB_DIM, CONV_FILTERS)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            grad_col = grad_conv_out @ conv_w.reshape(KERNEL_SIZE*EMB_DIM, CONV_FILTERS).T  # (B, d, K*E)

            # embedding gradient via col
            grad_e_pad = np.zeros_like(e_pad)
            # distribute grad_col back to e_pad
            # col was sliding_window_view of e_pad, so we can use the same view to add gradients
            # We'll do a simple loop for clarity (d=16, K=3, B<=64)
            for i in range(d):
                grad_e_pad[:, i:i+KERNEL_SIZE, :] += grad_col[:, i, :].reshape(B, KERNEL_SIZE, EMB_DIM)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, x, grad_e_pad[:, 1:1+d, :])  # remove padding
            grad_emb += L2 * emb

            # Adam update
            t += 1
            grads = [grad_emb, grad_conv_w.reshape(conv_w.shape), grad_conv_b, grad_fc_w, grad_fc_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1**t)
                v_hat = v[i] / (1 - BETA2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    # Magic: 0x434E4E31 ('CNN1')
    # Layout: int32 magic, d, E, F, C, K; then floats: emb[256*E], conv_w[K*E*F], conv_b[F], fc_w[F*C], fc_b[C]
    header = struct.pack("<6i", 0x434E4E31, d, EMB_DIM, CONV_FILTERS, C, KERNEL_SIZE)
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
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4], K = hd[5];
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L*(256*E + K*E*F + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256*E;
    const float *conv_b = conv_w + K*E*F;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *e_pad = (float *)malloc((d+2)*E * sizeof(float));
    float *conv_out = (float *)malloc(d*F * sizeof(float));
    float *pool = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup with padding
        memset(e_pad, 0, (d+2)*E*sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *src = emb + xi[j]*E;
            float *dst = e_pad + (j+1)*E;
            memcpy(dst, src, E*sizeof(float));
        }

        // Convolution (valid on padded input, output length d)
        for (int j = 0; j < d; j++) {
            float *out = conv_out + j*F;
            memcpy(out, conv_b, F*sizeof(float));
            for (int kk = 0; kk < K; kk++) {
                const float *win = e_pad + (j+kk)*E;
                const float *w = conv_w + (kk*E)*F;
                for (int f = 0; f < F; f++) {
                    float sum = 0.0f;
                    for (int e = 0; e < E; e++) sum += win[e] * w[e*F + f];
                    out[f] += sum;
                }
            }
            // ReLU
            for (int f = 0; f < F; f++) if (out[f] < 0) out[f] = 0;
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j*F + f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(e_pad); free(conv_out); free(pool); free(logits);
    return 0;
}
```