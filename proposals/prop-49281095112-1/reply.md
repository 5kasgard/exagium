```hypothesis
Family: label-cnn1d — a tiny 1D CNN over learned byte embeddings with global max-pooling.
Why it should beat Kneser-Ney: character-level CNNs capture local n-gram statistics non-linearly and share parameters across positions, giving stronger generalization than fixed-order count-based smoothing. The model is extremely small (≈8k parameters) so inference is a few thousand FLOPs/item, far cheaper than label-kn's large n-gram tables.
Failure signal: dev accuracy < 0.52 or inference cost (Ir/item) > 50000.
```

```python
"""label-cnn1d: 1D CNN over byte embeddings with global max-pooling for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x434E4E31  # 'CNN1'
  int32  d=16, emb_dim=16, n_filters=32, ksize=3, n_classes=65
  float32 embedding[256*emb_dim]
  float32 conv_w[n_filters*emb_dim*ksize]
  float32 conv_b[n_filters]
  float32 fc_w[n_filters*n_classes]
  float32 fc_b[n_classes]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
EMB_DIM = 16
N_FILTERS = 32
KSIZE = 3
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
PAD = KSIZE // 2  # 1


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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # --- parameter initialization ---
    # embedding: 256 x EMB_DIM
    scale = math.sqrt(6.0 / 256)
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * scale).astype(np.float32)

    # conv: N_FILTERS x EMB_DIM x KSIZE
    scale = math.sqrt(6.0 / (EMB_DIM * KSIZE))
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, EMB_DIM, KSIZE)) * scale).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)

    # fc: N_FILTERS x C
    scale = math.sqrt(6.0 / N_FILTERS)
    fc_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * scale).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-pad indices for convolution: we will pad embeddings on the fly
    # Indices for each position in the padded sequence (length d+2*PAD)
    # For each batch we gather embeddings for X_bytes[:, j] for j in 0..d-1

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (b, d)
            yb = y[idx]                # (b,)
            b = xb.shape[0]

            # --- forward ---
            # Embed: (b, d, EMB_DIM)
            x_emb = emb[xb]            # fancy indexing

            # Pad embeddings: (b, d+2, EMB_DIM)
            x_pad = np.pad(x_emb, ((0,0), (PAD, PAD), (0,0)), mode='constant')

            # Convolution: (b, d, N_FILTERS)
            conv_out = np.zeros((b, d, N_FILTERS), np.float32)
            for f in range(N_FILTERS):
                # vectorized over batch and positions
                # for each position p, dot(conv_w[f], x_pad[:, p:p+KSIZE])
                # We can do a loop over kernel positions (small KSIZE=3)
                acc = np.zeros((b, d), np.float32)
                for k in range(KSIZE):
                    # x_pad[:, p+k] shape (b, EMB_DIM)
                    # conv_w[f, :, k] shape (EMB_DIM,)
                    acc += x_pad[:, k:k+d] @ conv_w[f, :, k]
                conv_out[:, :, f] = np.maximum(acc + conv_b[f], 0.0)  # ReLU

            # Global max pooling over d positions -> (b, N_FILTERS)
            pool = conv_out.max(axis=1)

            # FC -> logits (b, C)
            logits = pool @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            probs /= b

            # --- backward ---
            # fc gradients
            grad_fc_w = pool.T @ probs + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)

            # pool gradients
            grad_pool = probs @ fc_w.T

            # conv_out gradients (max pooling backward)
            grad_conv = np.zeros_like(conv_out)
            # For each filter, find max positions per batch
            for f in range(N_FILTERS):
                max_pos = conv_out[:, :, f].argmax(axis=1)  # (b,)
                grad_conv[np.arange(b), max_pos, f] = grad_pool[:, f]

            # ReLU backward
            grad_conv *= (conv_out > 0)

            # conv_w and conv_b gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                for k in range(KSIZE):
                    # x_pad[:, k:k+d] shape (b, EMB_DIM)
                    # grad_conv[:, :, f] shape (b, d)
                    grad_conv_w[f, :, k] = x_pad[:, k:k+d].T @ grad_conv[:, :, f] + L2 * conv_w[f, :, k]
                grad_conv_b[f] = grad_conv[:, :, f].sum(axis=0)

            # embedding gradients
            grad_emb = np.zeros_like(emb)
            # For each position p in 0..d-1, the gradient flows from conv_out[:, p, :]
            # conv_out[:, p, f] = sum_k x_pad[:, p+k] @ conv_w[f, :, k] + b
            # So for each k, x_pad[:, p+k] gets grad from conv_out[:, p, :] @ conv_w[f, :, k]
            # We accumulate over p and f.
            for k in range(KSIZE):
                # p runs 0..d-1, so x_pad index = p+k
                # For each p, the gradient for x_pad[:, p+k] is grad_conv[:, p, :] @ conv_w[:, :, k].T
                # shape: (b, EMB_DIM)
                grad_xpad_k = grad_conv @ conv_w[:, :, k].T   # (b, d, EMB_DIM)
                # Now we need to add grad_xpad_k[:, p, :] to grad_emb[xb[:, p]]
                for p in range(d):
                    np.add.at(grad_emb, xb[:, p], grad_xpad_k[:, p, :])

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # --- Adam update ---
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- write weights ---
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, EMB_DIM, N_FILTERS, KSIZE, C)
    # flatten in order
    body = (
        emb.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], n_filters = hd[3], ksize = hd[4], n_classes = hd[5];
    if (d != 16 || emb_dim != 16 || n_filters != 32 || ksize != 3 || n_classes != 65) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 20 +
        256 * emb_dim * 4 +
        n_filters * emb_dim * ksize * 4 +
        n_filters * 4 +
        n_filters * n_classes * 4 +
        n_classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *conv_w = emb + 256 * emb_dim;
    const float *conv_b = conv_w + n_filters * emb_dim * ksize;
    const float *fc_w = conv_b + n_filters;
    const float *fc_b = fc_w + n_filters * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float x_emb[16][16];          // [d][emb_dim]
    float x_pad[18][16];          // [d+2][emb_dim]
    float conv_out[16][32];       // [d][n_filters]
    float pool[32];               // [n_filters]
    float logits[65];             // [n_classes]

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * emb_dim;
            for (int ed = 0; ed < emb_dim; ed++) x_emb[p][ed] = e[ed];
        }

        // Pad with zeros
        memset(x_pad, 0, sizeof(x_pad));
        for (int p = 0; p < d; p++)
            for (int ed = 0; ed < emb_dim; ed++)
                x_pad[p + 1][ed] = x_emb[p][ed];

        // Convolution + ReLU
        for (int f = 0; f < n_filters; f++) {
            const float *wf = conv_w + f * emb_dim * ksize;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float acc = b;
                for (int kk = 0; kk < ksize; kk++) {
                    const float *wfk = wf + kk * emb_dim;
                    const float *xpk = x_pad[p + kk];
                    for (int ed = 0; ed < emb_dim; ed++)
                        acc += xpk[ed] * wfk[ed];
                }
                conv_out[p][f] = acc > 0 ? acc : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < n_filters; f++) {
            float mx = conv_out[0][f];
            for (int p = 1; p < d; p++)
                if (conv_out[p][f] > mx) mx = conv_out[p][f];
            pool[f] = mx;
        }

        // FC layer
        for (int c = 0; c < n_classes; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < n_filters; f++)
                acc += pool[f] * fc_w[f * n_classes + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```