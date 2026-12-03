```hypothesis
Family: label-cnn. A tiny 1D CNN with multi-kernel convolutions over learned byte embeddings captures variable-length n-gram statistics via weight sharing and pooling. It should exceed Kneser-Ney by generalizing across similar contexts and modeling interactions nonlinearly. If dev accuracy falls below 0.50, the capacity or optimization is insufficient for this sequence length.
```

```python
"""label-cnn: 1D CNN over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed(256,32) -> conv1d(kernel=3, filters=128, valid) -> ReLU -> global max pool -> linear(128,65).
Adam lr=1e-3, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
EMBED_DIM = 32
NUM_FILTERS = 128
KERNEL_SIZE = 3
POOL_OUT = NUM_FILTERS  # after global max pool
CLASSES = 65  # from card, but we'll read


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    global CLASSES
    CLASSES = card["classes"]
    d = card["input"]["bytes"]  # 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    embed = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE, EMBED_DIM)) *
              math.sqrt(6.0 / (KERNEL_SIZE * EMBED_DIM))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    linear_w = (rng.uniform(-1, 1, (POOL_OUT, CLASSES)) *
                math.sqrt(6.0 / POOL_OUT)).astype(np.float32)
    linear_b = np.zeros(CLASSES, np.float32)

    params = [embed, conv_w, conv_b, linear_w, linear_b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute im2col indices for convolution (valid, stride=1)
    # Input length d=16, kernel=3 -> output length 14
    out_len = d - KERNEL_SIZE + 1  # 14
    # For each output position, we need KERNEL_SIZE * EMBED_DIM indices
    # We'll just loop in forward/backward for simplicity (small sizes)

    def forward_batch(x_batch):
        # x_batch: (B, d) uint8
        B = x_batch.shape[0]
        # Embedding lookup
        emb = embed[x_batch]  # (B, d, EMBED_DIM)
        # Convolution
        conv_out = np.zeros((B, out_len, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            w = conv_w[f]  # (KERNEL_SIZE, EMBED_DIM)
            b = conv_b[f]
            for p in range(out_len):
                # dot product over kernel
                conv_out[:, p, f] = np.sum(emb[:, p:p+KERNEL_SIZE] * w, axis=(1,2)) + b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over out_len
        pooled = np.max(conv_out, axis=1)  # (B, NUM_FILTERS)
        # Linear
        logits = pooled @ linear_w + linear_b  # (B, CLASSES)
        return emb, conv_out, pooled, logits

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax cross-entropy gradient
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B  # dL/dlogits
        loss = -np.log(np.maximum(probs[np.arange(B), y_batch] + 1.0/B, 1e-12)).mean()  # approx
        return loss, probs.astype(np.float32)

    def backward_batch(emb, conv_out, pooled, dlogits, x_batch):
        # dlogits: (B, CLASSES)
        B = dlogits.shape[0]
        # Linear grad
        dlinear_w = pooled.T @ dlogits
        dlinear_b = np.sum(dlogits, axis=0)
        dpooled = dlogits @ linear_w.T  # (B, NUM_FILTERS)

        # Max pool grad: route gradient to max positions
        # conv_out is after ReLU, shape (B, out_len, NUM_FILTERS)
        # We need to know where the max was. Since we only have the post-ReLU values,
        # we can recompute the max indices (deterministic: first max wins).
        # For each batch and filter, find argmax over out_len.
        max_idx = np.argmax(conv_out, axis=1)  # (B, NUM_FILTERS)
        dconv_out = np.zeros_like(conv_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                dconv_out[b, max_idx[b, f], f] = dpooled[b, f]

        # ReLU grad
        dconv_out[conv_out == 0] = 0

        # Convolution grad
        demb = np.zeros_like(emb)
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)

        for f in range(NUM_FILTERS):
            dconv_b[f] = np.sum(dconv_out[:, :, f])
            w = conv_w[f]
            for p in range(out_len):
                # dconv_out[:, p, f] shape (B,)
                grad = dconv_out[:, p, f][:, None, None]  # (B,1,1)
                # gradient w.r.t emb slice
                demb[:, p:p+KERNEL_SIZE] += grad * w
                # gradient w.r.t w
                dconv_w[f] += np.sum(grad * emb[:, p:p+KERNEL_SIZE], axis=0)

        # Embedding grad: accumulate over positions (emb is shared across positions)
        demb_flat = demb.reshape(-1, EMBED_DIM)
        x_flat = x_batch.ravel()
        dembed = np.zeros_like(embed)
        np.add.at(dembed, x_flat, demb_flat)

        return dembed, dconv_w, dconv_b, dlinear_w, dlinear_b

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            emb, conv_out, pooled, logits = forward_batch(xb)
            loss, dlogits = loss_and_grad(logits, yb)
            epoch_loss += loss * len(idx)
            batches += 1
            dembed, dconv_w, dconv_b, dlinear_w, dlinear_b = backward_batch(emb, conv_out, pooled, dlogits, xb)
            grads = [dembed, dconv_w, dconv_b, dlinear_w, dlinear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # sys.stderr.write(f"epoch {ep+1}/{epochs} loss {epoch_loss/n:.4f}\n")

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1')
    # d, embed_dim, num_filters, kernel_size, classes
    header = struct.pack("<6i", 0x434E4E31, d, EMBED_DIM, NUM_FILTERS, KERNEL_SIZE, CLASSES)
    # Flatten in order: embed, conv_w, conv_b, linear_w, linear_b
    body = (embed.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], embed_dim = hd[2], num_filters = hd[3], kernel_size = hd[4], classes = hd[5];
    if (d != 16 || embed_dim != 32 || num_filters != 128 || kernel_size != 3 || classes != 65) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    int out_len = d - kernel_size + 1;  // 14
    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += 256 * embed_dim;
    const float *conv_w = p; p += num_filters * kernel_size * embed_dim;
    const float *conv_b = p; p += num_filters;
    const float *linear_w = p; p += num_filters * classes;
    const float *linear_b = p; p += classes;
    long expected = 24 + 4L * (256L*embed_dim + num_filters*kernel_size*embed_dim + num_filters + num_filters*classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(d * embed_dim * sizeof(float));
    float *conv_out = malloc(out_len * num_filters * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * embed_dim;
            memcpy(emb + j * embed_dim, e, embed_dim * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_w + f * kernel_size * embed_dim;
            float b = conv_b[f];
            for (int p_idx = 0; p_idx < out_len; p_idx++) {
                float sum = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    const float *emb_slice = emb + (p_idx + kk) * embed_dim;
                    for (int c = 0; c < embed_dim; c++) {
                        sum += emb_slice[c] * w[kk * embed_dim + c];
                    }
                }
                conv_out[p_idx * num_filters + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < num_filters; f++) {
            float maxv = -1e30f;
            for (int p_idx = 0; p_idx < out_len; p_idx++) {
                float v = conv_out[p_idx * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear
        for (int c = 0; c < classes; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * linear_w[f * classes + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```