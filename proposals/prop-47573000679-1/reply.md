```hypothesis
Family: label-conv1d — a 1D CNN over learned byte embeddings with kernels 3,5,7 and global max-pooling.
Why: Character-level LM benefits from local n-gram features of varying lengths; convolutions learn these detectors
efficiently and max-pooling gives position invariance within the 16-byte window. This mimics Kneser-Ney's
multi-order interpolation but with learned features, and should exceed 0.5157 accuracy at ~10k Ir/item.
Failure: If dev accuracy ≤ 0.5157 or Ir/item > 50k, the inductive bias doesn't help over count-based smoothing.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
EMBED_DIM = 32
KERNEL_SIZES = [3, 5, 7]
FILTERS_PER_KERNEL = 48

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    V = 256
    N = X.shape[0]
    rng = np.random.default_rng(SEED)

    E = EMBED_DIM
    embed = (rng.normal(0, 0.01, (V, E))).astype(np.float32)

    conv_weights = []
    conv_biases = []
    total_filters = 0
    for ks in KERNEL_SIZES:
        w = (rng.normal(0, math.sqrt(2.0 / (ks * E)), (FILTERS_PER_KERNEL, ks, E))).astype(np.float32)
        b = np.zeros(FILTERS_PER_KERNEL, dtype=np.float32)
        conv_weights.append(w)
        conv_biases.append(b)
        total_filters += FILTERS_PER_KERNEL

    W_dense = (rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, C))).astype(np.float32)
    b_dense = np.zeros(C, dtype=np.float32)

    params = [embed] + conv_weights + conv_biases + [W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    steps_per_epoch = (N + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    for step in range(max_steps):
        idx = rng.choice(N, size=BATCH, replace=False)
        x_batch = X[idx]
        y_batch = y[idx]

        x_emb = embed[x_batch]

        pool_outs = []
        conv_outputs = []
        conv_inputs = []

        for ki, ks in enumerate(KERNEL_SIZES):
            F = FILTERS_PER_KERNEL
            W = conv_weights[ki]
            b = conv_biases[ki]
            L_out = d - ks + 1
            windows = np.lib.stride_tricks.sliding_window_view(x_emb, (ks, E), axis=(1,2)).squeeze(2)
            windows_flat = windows.reshape(BATCH, L_out, ks * E)
            W_flat = W.reshape(F, ks * E).T
            conv_out = windows_flat @ W_flat + b
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)
            pool_outs.append(pooled)
            conv_outputs.append(conv_out)
            conv_inputs.append(windows_flat)

        feat = np.concatenate(pool_outs, axis=1)
        logits = feat @ W_dense + b_dense

        grad_logits = softmax_cross_entropy_grad(logits, y_batch)

        grad_W_dense = feat.T @ grad_logits
        grad_b_dense = grad_logits.sum(axis=0)
        grad_feat = grad_logits @ W_dense.T

        grad_pool_outs = []
        offset = 0
        for ki in range(len(KERNEL_SIZES)):
            F = FILTERS_PER_KERNEL
            grad_pool_outs.append(grad_feat[:, offset:offset+F])
            offset += F

        grad_emb = np.zeros_like(x_emb)
        grad_conv_weights = []
        grad_conv_biases = []

        for ki, ks in enumerate(KERNEL_SIZES):
            F = FILTERS_PER_KERNEL
            grad_pooled = grad_pool_outs[ki]
            conv_out = conv_outputs[ki]
            windows_flat = conv_inputs[ki]
            L_out = d - ks + 1

            max_pos = conv_out.argmax(axis=1)
            mask = np.zeros_like(conv_out)
            mask[np.arange(BATCH)[:, None], max_pos, np.arange(F)] = 1.0
            grad_relu = grad_pooled[:, None, :] * mask
            grad_conv = grad_relu * (conv_out > 0)

            grad_W_flat = np.zeros((ks * E, F), dtype=np.float32)
            for b_idx in range(BATCH):
                grad_W_flat += windows_flat[b_idx].T @ grad_conv[b_idx]
            grad_conv_weights.append(grad_W_flat.T.reshape(F, ks, E))

            grad_b = grad_conv.sum(axis=(0,1))
            grad_conv_biases.append(grad_b)

            W_flat = conv_weights[ki].reshape(F, ks * E).T
            grad_windows_flat = grad_conv @ W_flat.T
            grad_windows = grad_windows_flat.reshape(BATCH, L_out, ks, E)
            for b_idx in range(BATCH):
                for l in range(L_out):
                    grad_emb[b_idx, l:l+ks] += grad_windows[b_idx, l]

        grad_embed = np.zeros_like(embed)
        for b_idx in range(BATCH):
            for pos in range(d):
                idx_v = x_batch[b_idx, pos]
                grad_embed[idx_v] += grad_emb[b_idx, pos]

        grad_embed += L2 * embed
        for ki in range(len(KERNEL_SIZES)):
            grad_conv_weights[ki] += L2 * conv_weights[ki]
        grad_W_dense += L2 * W_dense

        grads = [grad_embed] + grad_conv_weights + grad_conv_biases + [grad_W_dense, grad_b_dense]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    header = struct.pack("<iiiiii", 0x434F4E56, d, total_filters, C, EMBED_DIM, len(KERNEL_SIZES))
    for ks in KERNEL_SIZES:
        header += struct.pack("<i", ks)
    header += struct.pack("<i", FILTERS_PER_KERNEL)

    out = header
    out += embed.astype("<f4").tobytes()
    for ki in range(len(KERNEL_SIZES)):
        out += conv_weights[ki].astype("<f4").tobytes()
    for ki in range(len(KERNEL_SIZES)):
        out += conv_biases[ki].astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()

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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }

    int d = hd[1];
    int total_filters = hd[2];
    int C = hd[3];
    int E = hd[4];
    int num_kernels = hd[5];
    if (num_kernels != 3) { fprintf(stderr, "bad num_kernels\n"); return 3; }

    int kernel_sizes[3];
    int32_t *ptr = hd + 6;
    for (int i = 0; i < num_kernels; i++) {
        kernel_sizes[i] = ptr[i];
    }
    int filters_per_kernel = ptr[num_kernels];

    long expected = 24 + num_kernels * 4;
    expected += 256L * E * 4;
    for (int i = 0; i < num_kernels; i++) {
        expected += (long)filters_per_kernel * kernel_sizes[i] * E * 4;
    }
    expected += (long)total_filters * 4;
    expected += (long)total_filters * C * 4;
    expected += (long)C * 4;

    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *embed = (float *)(ptr + num_kernels + 1);
    float *conv_weights[3];
    float *conv_biases[3];
    float *p = embed + 256 * E;
    for (int i = 0; i < num_kernels; i++) {
        conv_weights[i] = p;
        p += filters_per_kernel * kernel_sizes[i] * E;
    }
    for (int i = 0; i < num_kernels; i++) {
        conv_biases[i] = p;
        p += filters_per_kernel;
    }
    float *W_dense = p;
    p += total_filters * C;
    float *b_dense = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_buf = malloc(sizeof(float) * d * E);
    float *feat = malloc(sizeof(float) * total_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            memcpy(emb_buf + j * E, e, E * sizeof(float));
        }

        int feat_idx = 0;
        for (int ki = 0; ki < num_kernels; ki++) {
            int ks = kernel_sizes[ki];
            int F = filters_per_kernel;
            int L_out = d - ks + 1;
            const float *W = conv_weights[ki];
            const float *b = conv_biases[ki];

            for (int f = 0; f < F; f++) {
                float max_val = -1e30f;
                for (int l = 0; l < L_out; l++) {
                    float sum = b[f];
                    for (int kk = 0; kk < ks; kk++) {
                        const float *e = emb_buf + (l + kk) * E;
                        const float *w = W + (f * ks + kk) * E;
                        for (int e_idx = 0; e_idx < E; e_idx++) {
                            sum += e[e_idx] * w[e_idx];
                        }
                    }
                    if (sum > 0 && sum > max_val) max_val = sum;
                }
                feat[feat_idx++] = max_val;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < total_filters; f++) {
                sum += feat[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```