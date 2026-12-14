```hypothesis
We propose label-charconv: a character-level convolutional network with shared byte embeddings, learned positional encodings, a 1D depthwise-separable convolution (kernel 3), global max pooling, and a linear classifier. This architecture captures local n-gram features efficiently while generalizing better than fixed n-gram models like Kneser-Ney, and remains lightweight for CPU inference. If dev accuracy does not exceed 0.5157 (label-kn) or inference cost exceeds label-gbdt's ~130k Ir/item, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

EMB_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZE = 3
BATCH = 64
LR = 1e-3
L2 = 1e-4
SEED = 1
MAX_EPOCHS = 20
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    emb = rng.normal(0, 0.02, (256, EMB_DIM)).astype(np.float32)
    pos_emb = rng.normal(0, 0.02, (d, EMB_DIM)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL_SIZE)), (NUM_FILTERS, EMB_DIM, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, pos_emb, conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    pad = KERNEL_SIZE // 2
    def im2col(x_emb):
        B, d, E = x_emb.shape
        x_pad = np.pad(x_emb, ((0,0),(pad,pad),(0,0)), mode='constant')
        col = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL_SIZE, E), axis=(1,2))
        return col.reshape(B, d, -1)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            x_emb = emb[x_batch]
            x_emb += pos_emb
            col = im2col(x_emb)
            conv_w_flat = conv_w.transpose(1,2,0).reshape(-1, NUM_FILTERS)
            conv_out = col @ conv_w_flat + conv_b
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)
            logits = pool_out @ lin_w + lin_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs.copy()
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_lin_w = pool_out.T @ grad_logits
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T

            max_mask = (relu_out == pool_out[:, None, :])
            grad_relu = max_mask * grad_pool[:, None, :]
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w_flat = col.transpose(0,2,1) @ grad_conv
            grad_conv_w_flat = grad_conv_w_flat.sum(axis=0)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_col = grad_conv @ conv_w_flat.T

            grad_col_reshaped = grad_col.reshape(B, d, KERNEL_SIZE, EMB_DIM)
            grad_x_pad = np.zeros((B, d + 2*pad, EMB_DIM), dtype=np.float32)
            for i in range(d):
                grad_x_pad[:, i:i+KERNEL_SIZE, :] += grad_col_reshaped[:, i, :, :]
            grad_x_emb = grad_x_pad[:, pad:pad+d, :]

            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, x_batch.flatten(), grad_x_emb.reshape(-1, EMB_DIM))
            grad_pos_emb = grad_x_emb.sum(axis=0)

            grad_conv_w = grad_conv_w_flat.reshape(EMB_DIM, KERNEL_SIZE, NUM_FILTERS).transpose(2,0,1)

            grad_emb += L2 * emb
            grad_pos_emb += L2 * pos_emb
            grad_conv_w += L2 * conv_w
            grad_conv_b += L2 * conv_b
            grad_lin_w += L2 * lin_w
            grad_lin_b += L2 * lin_b

            t += 1
            grads = [grad_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    header = struct.pack("<6i", 0x434E4E31, d, EMB_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    long expected = 24L + 4L * (256L * E + d * E + F * E * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *pos_emb = emb + 256L * E;
    const float *conv_w = pos_emb + d * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *exp_logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            const float *pe = pos_emb + (long)p * E;
            float *dst = x_emb + (long)p * E;
            for (int j = 0; j < E; j++) dst[j] = e[j] + pe[j];
        }

        int pad = K / 2;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int ip = p + kk - pad;
                    if (ip >= 0 && ip < d) {
                        const float *w = conv_w + ((long)f * E * K + kk * E);
                        const float *in = x_emb + (long)ip * E;
                        for (int j = 0; j < E; j++) sum += in[j] * w[j];
                    }
                }
                conv_out[(long)p * F + f] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[(long)p * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[(long)f * C + c];
            logits[c] = sum;
        }

        float max_logit = -1e30f;
        for (int c = 0; c < C; c++) if (logits[c] > max_logit) max_logit = logits[c];
        float sum_exp = 0;
        for (int c = 0; c < C; c++) {
            exp_logits[c] = expf(logits[c] - max_logit);
            sum_exp += exp_logits[c];
        }
        unsigned char best = 0;
        float best_prob = -1;
        for (int c = 0; c < C; c++) {
            float prob = exp_logits[c] / sum_exp;
            if (prob > best_prob) { best_prob = prob; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```