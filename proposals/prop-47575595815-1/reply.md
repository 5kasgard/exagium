```hypothesis
Family: label-cnn (multi-kernel 1D CNN with global max pooling). It captures variable-length n-grams (3,5,7) with weight sharing across the 16-byte context, generalizing better than fixed-order Kneser-Ney. Embedding dim 32, 64 filters per kernel, ReLU, dense to 65 classes. Trained with Adam (lr=1e-3, L2=1e-4, batch 64, 20 epochs). If dev accuracy ≤ 0.5157 (label-kn), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
F = 64          # filters per kernel size
KERNELS = [3, 5, 7]
C = 65          # number of classes (fixed by task)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def pad1d(x, k):
    # x: (16, D), pad symmetrically to keep length 16
    p = k // 2
    return np.pad(x, ((p, p), (0, 0)), mode='constant')

def conv1d(x, W, b):
    # x: (16, D), W: (K, D, F), b: (F,)
    K = W.shape[0]
    xp = pad1d(x, K)
    out = np.zeros((16, F), dtype=np.float32)
    for i in range(16):
        window = xp[i:i+K]  # (K, D)
        out[i] = np.tensordot(window, W, axes=([0,1],[0,1])) + b
    return out

def max_pool(x):
    # x: (16, F) -> (F,)
    return np.max(x, axis=0)

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    N = logits.shape[0]
    probs = softmax(logits)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == 65

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    conv_W = []
    conv_b = []
    for k in KERNELS:
        conv_W.append((rng.normal(0, math.sqrt(2.0/(k*D)), (k, D, F))).astype(np.float32))
        conv_b.append(np.zeros(F, dtype=np.float32))
    dense_W = (rng.normal(0, math.sqrt(2.0/(len(KERNELS)*F)), (len(KERNELS)*F, C))).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [emb] + conv_W + conv_b + [dense_W, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]
            yb = y[idx]
            bs = len(yb)

            # forward
            # embed: (bs, 16, D)
            x_emb = emb[xb]  # (bs, 16, D)

            # conv + relu + maxpool for each kernel
            pooled = []
            conv_outs = []
            for ki, k in enumerate(KERNELS):
                W = conv_W[ki]
                b = conv_b[ki]
                # vectorized conv for batch
                xp = np.pad(x_emb, ((0,0), (k//2, k//2), (0,0)), mode='constant')
                # im2col: (bs, 16, K, D) -> (bs*16, K*D)
                patches = np.lib.stride_tricks.sliding_window_view(xp, (K, D), axis=(1,2))  # (bs, 16, 1, K, D)
                patches = patches.reshape(bs, 16, K*D)
                # (bs*16, K*D) @ (K*D, F) -> (bs*16, F)
                out = patches.reshape(-1, K*D) @ W.reshape(K*D, F) + b
                out = out.reshape(bs, 16, F)
                out = np.maximum(out, 0)  # ReLU
                conv_outs.append(out)
                pooled.append(np.max(out, axis=1))  # (bs, F)

            # concatenate pooled features
            feat = np.concatenate(pooled, axis=1)  # (bs, 3*F)
            logits = feat @ dense_W + dense_b  # (bs, C)

            # loss gradient
            grad_logits = cross_entropy_grad(logits, yb)  # (bs, C)

            # backward
            # dense
            grad_dense_W = feat.T @ grad_logits + L2 * dense_W
            grad_dense_b = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ dense_W.T  # (bs, 3*F)

            # split grad_feat per kernel
            grad_pooled = np.split(grad_feat, len(KERNELS), axis=1)  # list of (bs, F)

            grad_conv_W = []
            grad_conv_b = []
            grad_emb = np.zeros_like(emb)

            for ki, k in enumerate(KERNELS):
                gp = grad_pooled[ki]  # (bs, F)
                # maxpool backward: only max positions get gradient
                out = conv_outs[ki]  # (bs, 16, F)
                max_mask = (out == np.max(out, axis=1, keepdims=True)).astype(np.float32)
                # distribute gradient to max positions (if multiple max, split equally)
                count = max_mask.sum(axis=1, keepdims=True)
                max_mask = max_mask / np.maximum(count, 1)
                grad_out = max_mask * gp[:, None, :]  # (bs, 16, F)

                # ReLU backward
                grad_out = grad_out * (out > 0)

                # conv backward
                # grad_conv_W: (K, D, F)
                xp = np.pad(x_emb, ((0,0), (k//2, k//2), (0,0)), mode='constant')
                patches = np.lib.stride_tricks.sliding_window_view(xp, (K, D), axis=(1,2))
                patches = patches.reshape(bs, 16, K*D)
                grad_W = patches.reshape(-1, K*D).T @ grad_out.reshape(-1, F)
                grad_conv_W.append(grad_W.reshape(K, D, F) + L2 * conv_W[ki])
                grad_conv_b.append(grad_out.sum(axis=(0,1)))

                # grad_emb: need to accumulate from patches
                # grad_patches = grad_out @ W.T  (bs*16, K*D)
                grad_patches = grad_out.reshape(-1, F) @ conv_W[ki].reshape(K*D, F).T
                grad_patches = grad_patches.reshape(bs, 16, K, D)
                # scatter add to x_emb gradients
                # we can use np.add.at on a zero array of shape (bs, 16+2p, D) then crop
                p = k//2
                grad_xp = np.zeros((bs, 16+2*p, D), dtype=np.float32)
                for i in range(16):
                    grad_xp[:, i:i+K, :] += grad_patches[:, i]
                grad_emb_part = grad_xp[:, p:p+16, :]
                # accumulate into grad_emb via indexing
                np.add.at(grad_emb, xb[idx], grad_emb_part)

            grad_emb += L2 * emb

            # collect grads in same order as params
            grads = [grad_emb] + grad_conv_W + grad_conv_b + [grad_dense_W, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    # layout: magic, D, F, num_kernels, kernels[3], C
    # then emb (256, D)
    # for each kernel: W (K, D, F), b (F)
    # dense_W (3*F, C), dense_b (C)
    header = struct.pack("<6i", MAGIC, D, F, len(KERNELS), *KERNELS, C)
    body = emb.astype("<f4").tobytes()
    for ki in range(len(KERNELS)):
        body += conv_W[ki].astype("<f4").tobytes()
        body += conv_b[ki].astype("<f4").tobytes()
    body += dense_W.astype("<f4").tobytes()
    body += dense_b.astype("<f4").tobytes()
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

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], F = hd[2], nk = hd[3];
    int kernels[3];
    kernels[0] = hd[4]; kernels[1] = hd[5]; kernels[2] = hd[6];
    int C = hd[7];
    if (C != 65 || nk != 3 || D != 32 || F != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 8);
    const float *emb = ptr; ptr += 256 * D;
    const float *conv_W[3], *conv_b[3];
    for (int ki = 0; ki < 3; ki++) {
        int K = kernels[ki];
        conv_W[ki] = ptr; ptr += K * D * F;
        conv_b[ki] = ptr; ptr += F;
    }
    const float *dense_W = ptr; ptr += 3 * F * C;
    const float *dense_b = ptr; ptr += C;

    long expected = 24 + 4L * (256*D + (kernels[0]*D*F + F) + (kernels[1]*D*F + F) + (kernels[2]*D*F + F) + 3*F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(16 * D * sizeof(float));
    float *conv_out = malloc(16 * F * sizeof(float));
    float *pooled = malloc(3 * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // embedding lookup
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * D;
            memcpy(x_emb + t * D, e, D * sizeof(float));
        }

        // conv + relu + maxpool for each kernel
        float *p = pooled;
        for (int ki = 0; ki < 3; ki++) {
            int K = kernels[ki];
            int pad = K / 2;
            const float *W = conv_W[ki];
            const float *b = conv_b[ki];
            // compute conv_out[16][F]
            for (int t = 0; t < 16; t++) {
                for (int f = 0; f < F; f++) {
                    float sum = b[f];
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t + kk - pad;
                        if (idx >= 0 && idx < 16) {
                            const float *xe = x_emb + idx * D;
                            const float *w = W + (kk * D + 0) * F + f; // W[kk, :, f] stride F
                            for (int d = 0; d < D; d++) {
                                sum += xe[d] * w[d * F];
                            }
                        }
                    }
                    conv_out[t * F + f] = sum > 0 ? sum : 0;
                }
            }
            // maxpool over t
            for (int f = 0; f < F; f++) {
                float mx = conv_out[f];
                for (int t = 1; t < 16; t++) {
                    float v = conv_out[t * F + f];
                    if (v > mx) mx = v;
                }
                *p++ = mx;
            }
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int j = 0; j < 3*F; j++) {
                sum += pooled[j] * dense_W[j * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```