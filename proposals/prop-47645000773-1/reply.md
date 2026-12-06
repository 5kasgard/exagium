```hypothesis
Propose a new "label-cnn" family: a 1D convolutional network with byte embeddings, multiple kernel sizes (2,3,4), ReLU, global max pooling, and a linear output. It should beat Kneser-Ney because convolutions capture local n-gram patterns of varying lengths with shared embeddings and non-linearities, while max pooling selects the most salient features – a learned analogue of n-gram counting with better generalization. If dev accuracy is below 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32                     # embedding dimension
KERNEL_SIZES = [2, 3, 4]   # convolution kernel sizes
NUM_FILTERS = 64           # filters per kernel size
BATCH = 64
LR = 1e-3
L2 = 1e-4
SEED = 1
MAX_EPOCHS = 50
SAMPLES = 600000

MAGIC = 0x434E4E31  # "CNN1"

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
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16
    N = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    conv_w = []
    conv_b = []
    for k in KERNEL_SIZES:
        w = rng.normal(0, math.sqrt(2.0 / (k * E)), (k, E, NUM_FILTERS)).astype(np.float32)
        b = np.zeros(NUM_FILTERS, np.float32)
        conv_w.append(w)
        conv_b.append(b)
    total_filters = NUM_FILTERS * len(KERNEL_SIZES)
    fc_w = rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb] + [p for pair in zip(conv_w, conv_b) for p in pair] + [fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        B = X_batch.shape[0]
        emb_out = emb[X_batch]                     # (B, 16, E)
        pooled = []
        conv_caches = []
        for idx, k in enumerate(KERNEL_SIZES):
            w = conv_w[idx]
            b = conv_b[idx]
            L = 16 - k + 1
            # im2col via sliding window view
            col = np.lib.stride_tricks.sliding_window_view(emb_out, (k, E), axis=(1, 2))  # (B, L, k, E)
            col = col.reshape(B, L, k * E)
            conv = np.einsum('bli,iof->blf', col, w) + b   # (B, L, F)
            relu = np.maximum(conv, 0)
            argmax = np.argmax(relu, axis=1)               # (B, F)
            max_vals = relu[np.arange(B)[:, None], argmax, np.arange(NUM_FILTERS)]  # (B, F)
            pooled.append(max_vals)
            conv_caches.append((col, relu, argmax))
        feat = np.concatenate(pooled, axis=1)              # (B, total_filters)
        logits = feat @ fc_w + fc_b                        # (B, C)
        return logits, (emb_out, conv_caches, feat)

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    def backward(grad_logits, cache):
        emb_out, conv_caches, feat = cache
        B = grad_logits.shape[0]
        # FC backward
        grad_fc_w = feat.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)
        grad_feat = grad_logits @ fc_w.T

        # Split gradient per kernel
        grad_pooled = []
        start = 0
        for _ in KERNEL_SIZES:
            end = start + NUM_FILTERS
            grad_pooled.append(grad_feat[:, start:end])
            start = end

        grad_emb_out = np.zeros_like(emb_out)
        grad_conv_w = []
        grad_conv_b = []
        for idx, k in enumerate(KERNEL_SIZES):
            col, relu, argmax = conv_caches[idx]
            L = 16 - k + 1
            # Max pooling backward
            grad_relu = np.zeros_like(relu)
            b_idx = np.arange(B)[:, None]
            f_idx = np.arange(NUM_FILTERS)[None, :]
            grad_relu[b_idx, argmax, f_idx] = grad_pooled[idx]
            # ReLU backward
            grad_conv = grad_relu * (relu > 0)
            # Conv weight/bias backward
            w_flat = conv_w[idx].reshape(k * E, NUM_FILTERS)
            grad_w_flat = np.einsum('bli,blf->if', col, grad_conv)  # (k*E, F)
            grad_w = grad_w_flat.reshape(k, E, NUM_FILTERS)
            grad_b = grad_conv.sum(axis=(0, 1))
            # Conv input backward
            grad_col = np.einsum('blf,fo->bli', grad_conv, w_flat)  # (B, L, k*E)
            grad_col = grad_col.reshape(B, L, k, E)
            for t in range(L):
                grad_emb_out[:, t:t + k, :] += grad_col[:, t, :, :]
            grad_conv_w.append(grad_w)
            grad_conv_b.append(grad_b)

        # Embedding backward (scatter-add)
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, X_batch.ravel(), grad_emb_out.reshape(-1, E))

        # Assemble gradients in param order
        grads = [grad_emb]
        for gw, gb in zip(grad_conv_w, grad_conv_b):
            grads.append(gw)
            grads.append(gb)
        grads.append(grad_fc_w)
        grads.append(grad_fc_b)

        # L2 regularization (on weights only)
        for i, p in enumerate(params):
            if p.ndim > 1:
                grads[i] += L2 * p
        return grads

    # Training loop
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / N))):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward(X_batch)
            loss, grad_logits = loss_and_grad(logits, y_batch)
            grads = backward(grad_logits, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Serialize weights
    out = bytearray()
    out += struct.pack("<4i", MAGIC, d, E, len(KERNEL_SIZES))
    out += struct.pack(f"<{len(KERNEL_SIZES)}i", *KERNEL_SIZES)
    out += struct.pack("<2i", NUM_FILTERS, C)
    out += emb.astype("<f4").tobytes()
    for w, b in zip(conv_w, conv_b):
        out += w.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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

    int d = hd[1];           // 16
    int E = hd[2];           // embedding dim
    int num_kernels = hd[3]; // 3
    if (num_kernels != 3) { fprintf(stderr, "unexpected num_kernels\n"); return 3; }

    int32_t *kernels = hd + 4;
    int k0 = kernels[0], k1 = kernels[1], k2 = kernels[2];
    int KERNEL_SIZES[3] = {k0, k1, k2};
    int NUM_FILTERS = kernels[3];
    int C = kernels[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    const float *ptr = (const float *)(kernels + 5);
    const float *emb = ptr; ptr += 256 * E;

    const float *conv_w[3];
    const float *conv_b[3];
    for (int i = 0; i < 3; i++) {
        int k = KERNEL_SIZES[i];
        conv_w[i] = ptr; ptr += k * E * NUM_FILTERS;
        conv_b[i] = ptr; ptr += NUM_FILTERS;
    }
    int total_filters = NUM_FILTERS * 3;
    const float *fc_w = ptr; ptr += total_filters * C;
    const float *fc_b = ptr; ptr += C;

    // Validate total size
    long expected = 24 + 4 * num_kernels + 8;
    expected += 4L * (256L * E);
    for (int i = 0; i < 3; i++) expected += 4L * (KERNEL_SIZES[i] * E * NUM_FILTERS + NUM_FILTERS);
    expected += 4L * (total_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float emb_out[16][32];          // max E=32
    float conv_out[16][64];         // max L=15, max F=64
    float feat[192];                // max total_filters=192
    float logits[65];               // max C=65

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) emb_out[t][j] = e[j];
        }

        // Convolutions + max pooling
        int feat_idx = 0;
        for (int ki = 0; ki < 3; ki++) {
            int kw = KERNEL_SIZES[ki];
            int L = 16 - kw + 1;
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            for (int f = 0; f < NUM_FILTERS; f++) {
                float max_val = -1e30f;
                for (int t = 0; t < L; t++) {
                    float sum = b[f];
                    for (int kk = 0; kk < kw; kk++) {
                        const float *w_ptr = w + (kk * E + 0) * NUM_FILTERS + f;
                        const float *e_ptr = emb_out[t + kk];
                        for (int j = 0; j < E; j++) sum += e_ptr[j] * w_ptr[j * NUM_FILTERS];
                    }
                    if (sum > max_val) max_val = sum;
                }
                feat[feat_idx++] = max_val > 0 ? max_val : 0.0f; // ReLU
            }
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < total_filters; f++) sum += feat[f] * fc_w[f * C + c];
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