```hypothesis
We propose label-cnn: a character-level CNN with embeddings, multiple kernel sizes (2-5), max-pooling, and a linear output. It captures local n-gram statistics like Kneser-Ney but learns distributed representations that generalize to unseen sequences. With 24k training examples it should exceed the 0.5157 dev accuracy of the interpolated modified Kneser-Ney baseline. If dev accuracy stays below 0.50, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on the last 20% of train.in)
E = 32                    # embedding dimension
KERNEL_SIZES = [2, 3, 4, 5]
NUM_FILTERS = 64          # per kernel size
BATCH = 64
LR = 1e-3
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_params = []  # list of (W, b) for each kernel size
    total_filters = 0
    for K in KERNEL_SIZES:
        fan_in = K * E
        W = (rng.uniform(-1, 1, (NUM_FILTERS, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b = np.zeros(NUM_FILTERS, np.float32)
        conv_params.append([W, b])
        total_filters += NUM_FILTERS
    W_out = (rng.uniform(-1, 1, (total_filters, C)) * math.sqrt(6.0 / total_filters)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb] + [p for pair in conv_params for p in pair] + [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding
            emb_x = emb[xb]      # (B, d, E)
            pool_outs = []
            relu_outs = []       # store for backward
            argmax_pools = []    # store argmax indices for max pooling
            windows_list = []    # store windows for backward

            for ki, K in enumerate(KERNEL_SIZES):
                W_conv, b_conv = conv_params[ki]
                num_windows = d - K + 1
                # Create windows: (B, num_windows, K*E)
                windows = np.lib.stride_tricks.sliding_window_view(emb_x, (K, E), axis=(1,2))
                windows = windows.reshape(B, num_windows, K * E)
                windows_list.append(windows)

                conv_out = windows @ W_conv.T + b_conv      # (B, num_windows, NUM_FILTERS)
                relu_out = np.maximum(conv_out, 0)
                relu_outs.append(relu_out)

                # Max pooling over windows
                pool_out = relu_out.max(axis=1)             # (B, NUM_FILTERS)
                argmax = relu_out.argmax(axis=1)            # (B, NUM_FILTERS)
                pool_outs.append(pool_out)
                argmax_pools.append(argmax)

            concat_pool = np.concatenate(pool_outs, axis=1)  # (B, total_filters)
            logits = concat_pool @ W_out + b_out             # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                               # (B, C)

            # Backward: output layer
            dW_out = concat_pool.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)
            dconcat_pool = dlogits @ W_out.T                 # (B, total_filters)

            # Backward through conv blocks
            dembed = np.zeros_like(emb_x)                    # (B, d, E)
            grads = [None] * len(params)
            grad_idx = len(params) - 1
            grads[grad_idx] = dW_out; grad_idx -= 1
            grads[grad_idx] = db_out; grad_idx -= 1

            # Split dconcat_pool per kernel size
            offset = 0
            for ki, K in enumerate(KERNEL_SIZES):
                nf = NUM_FILTERS
                dpool = dconcat_pool[:, offset:offset+nf]
                offset += nf

                relu_out = relu_outs[ki]
                argmax = argmax_pools[ki]
                windows = windows_list[ki]
                W_conv, b_conv = conv_params[ki]

                # Max pool backward
                drelu = np.zeros_like(relu_out)
                for b_idx in range(B):
                    for f in range(nf):
                        drelu[b_idx, argmax[b_idx, f], f] = dpool[b_idx, f]

                # ReLU backward
                dconv = drelu * (relu_out > 0)

                # Conv backward
                dW_conv = dconv.transpose(1, 0, 2).reshape(num_windows * B, nf).T @ windows.reshape(num_windows * B, K * E)
                db_conv = dconv.sum(axis=(0,1))
                dwindows = dconv @ W_conv                    # (B, num_windows, K*E)
                dwindows = dwindows.reshape(B, num_windows, K, E)

                # Accumulate to embedding gradient
                for k_off in range(K):
                    dembed[:, k_off:k_off+num_windows, :] += dwindows[:, :, k_off, :]

                grads[grad_idx] = dW_conv + L2 * W_conv; grad_idx -= 1
                grads[grad_idx] = db_conv; grad_idx -= 1

            # Embedding backward
            demb = np.zeros_like(emb)
            for b_idx in range(B):
                for pos in range(d):
                    demb[xb[b_idx, pos]] += dembed[b_idx, pos]
            grads[grad_idx] = demb + L2 * emb; grad_idx -= 1

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    # Magic: 0x434E4E31 ("CNN1")
    header = struct.pack("<5i", 0x434E4E31, d, E, len(KERNEL_SIZES), C)
    for K in KERNEL_SIZES:
        header += struct.pack("<2i", K, NUM_FILTERS)
    body = emb.astype("<f4").tobytes()
    for W_conv, b_conv in conv_params:
        body += W_conv.astype("<f4").tobytes()
        body += b_conv.astype("<f4").tobytes()
    body += W_out.astype("<f4").tobytes()
    body += b_out.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], nk = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    int kernel_sizes[8], num_filters[8];
    unsigned char *p = wb + 20;
    for (int i = 0; i < nk; i++) {
        kernel_sizes[i] = ((int32_t*)p)[0];
        num_filters[i] = ((int32_t*)p)[1];
        p += 8;
    }
    float *emb = (float *)p; p += 256 * E * sizeof(float);
    float **W_conv = malloc(nk * sizeof(float*));
    float **b_conv = malloc(nk * sizeof(float*));
    for (int i = 0; i < nk; i++) {
        int K = kernel_sizes[i], nf = num_filters[i];
        W_conv[i] = (float *)p; p += nf * K * E * sizeof(float);
        b_conv[i] = (float *)p; p += nf * sizeof(float);
    }
    int total_filters = 0;
    for (int i = 0; i < nk; i++) total_filters += num_filters[i];
    float *W_out = (float *)p; p += total_filters * C * sizeof(float);
    float *b_out = (float *)p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_x = malloc(d * E * sizeof(float));
    float *concat_pool = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *window_buf = malloc(5 * E * sizeof(float));  // max K=5

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + xi[j] * E;
            float *dst = emb_x + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        int pool_idx = 0;
        for (int ki = 0; ki < nk; ki++) {
            int K = kernel_sizes[ki], nf = num_filters[ki];
            int num_windows = d - K + 1;
            float *W = W_conv[ki], *b = b_conv[ki];

            for (int f = 0; f < nf; f++) {
                float best = -1e30f;
                for (int w = 0; w < num_windows; w++) {
                    // build window
                    float *wp = window_buf;
                    for (int kk = 0; kk < K; kk++) {
                        memcpy(wp, emb_x + (w + kk) * E, E * sizeof(float));
                        wp += E;
                    }
                    // dot product
                    float sum = b[f];
                    const float *wf = W + f * K * E;
                    for (int kk = 0; kk < K * E; kk++) sum += window_buf[kk] * wf[kk];
                    // ReLU
                    if (sum < 0) sum = 0;
                    if (sum > best) best = sum;
                }
                concat_pool[pool_idx++] = best;
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < total_filters; f++) sum += concat_pool[f] * W_out[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```