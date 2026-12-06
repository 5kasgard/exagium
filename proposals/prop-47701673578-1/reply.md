```hypothesis
We propose a character-level CNN (label-cnn) with embeddings, multiple filter widths (3,4,5), ReLU, global max pooling, and a linear output. Convolution shares weights across positions, capturing local n-gram features of varying lengths; max pooling provides position invariance within the 16-byte context. This differs from existing MLP/n-gram families by using weight sharing and pooling, which should better model character sequences. If dev accuracy does not exceed 0.5157 (Kneser-Ney), the hypothesis fails.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embedding (256xE), conv filters (widths 3,4,5 x 64 each), ReLU, global max pool, linear to 65 classes.
Deterministic (seed 1), single thread, Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
E = 32
FILTER_WIDTHS = (3, 4, 5)
NUM_FILTERS = 64
TOTAL_FILTERS = NUM_FILTERS * len(FILTER_WIDTHS)
MAGIC = 0x434E4E31  # 'CNN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    seq_len = card["input"]["bytes"]
    C = card["classes"]
    assert seq_len == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, seq_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    conv_w = []
    conv_b = []
    for w in FILTER_WIDTHS:
        fan_in = w * E
        conv_w.append((rng.uniform(-1, 1, (NUM_FILTERS, w, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32))
        conv_b.append(np.zeros(NUM_FILTERS, np.float32))
    W_out = (rng.uniform(-1, 1, (TOTAL_FILTERS, C)) * math.sqrt(6.0 / TOTAL_FILTERS)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb] + conv_w + conv_b + [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward
            emb_x = emb[xb]  # (bsz, seq_len, E)
            pooled = []
            conv_outs = []
            windows_list = []
            for wi, w in enumerate(FILTER_WIDTHS):
                W = conv_w[wi]
                b = conv_b[wi]
                windows = sliding_window_view(emb_x, (w, E), axis=(1, 2))  # (bsz, seq_len-w+1, w, E)
                windows_list.append(windows)
                # (bsz, seq_len-w+1, NUM_FILTERS)
                conv_out = np.einsum('bpwe,fwe->bpf', windows, W) + b
                conv_out = np.maximum(conv_out, 0, dtype=np.float32)
                conv_outs.append(conv_out)
                pooled.append(np.max(conv_out, axis=1))  # (bsz, NUM_FILTERS)
            feats = np.concatenate(pooled, axis=1)  # (bsz, TOTAL_FILTERS)
            logits = feats @ W_out + b_out  # (bsz, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs_y = probs[np.arange(bsz), yb]
            loss = -np.log(probs_y + 1e-12).mean()

            # Backward
            grad_logits = probs.astype(np.float32)
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz

            grad_W_out = feats.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)

            grad_feats = grad_logits @ W_out.T  # (bsz, TOTAL_FILTERS)

            grad_conv_w = [np.zeros_like(cw) for cw in conv_w]
            grad_conv_b = [np.zeros_like(cb) for cb in conv_b]
            grad_emb = np.zeros_like(emb)

            offset = 0
            for wi, w in enumerate(FILTER_WIDTHS):
                num_f = NUM_FILTERS
                grad_pooled = grad_feats[:, offset:offset+num_f]  # (bsz, num_f)
                offset += num_f

                # Max pool backward: route gradient to max positions
                conv_out = conv_outs[wi]
                windows = windows_list[wi]
                # (bsz, seq_len-w+1, num_f) indicator of max
                max_mask = (conv_out == np.max(conv_out, axis=1, keepdims=True)).astype(np.float32)
                # Distribute gradient equally among max positions
                max_counts = max_mask.sum(axis=1, keepdims=True)  # (bsz, 1, num_f)
                grad_conv = grad_pooled[:, None, :] * max_mask / np.maximum(max_counts, 1)

                # ReLU backward
                grad_conv[conv_out <= 0] = 0.0

                # Convolution backward
                # grad_conv_w: (num_f, w, E)
                grad_conv_w[wi] = np.einsum('bpf,bpwe->fwe', grad_conv, windows) + L2 * conv_w[wi]
                grad_conv_b[wi] = grad_conv.sum(axis=(0, 1))

                # Gradient wrt windows (bsz, seq_len-w+1, w, E)
                grad_windows = np.einsum('bpf,fwe->bpwe', grad_conv, conv_w[wi])

                # Accumulate to grad_emb (bsz, seq_len, E)
                # windows are views, so we can add via scatter
                for p in range(seq_len - w + 1):
                    grad_emb[idx, p:p+w] += grad_windows[:, p]

            # Embedding gradient
            # grad_emb already accumulated per batch; now scatter to global emb
            np.add.at(grad_emb, xb.ravel(), grad_emb.reshape(-1, E))

            grads = [grad_emb] + grad_conv_w + grad_conv_b + [grad_W_out, grad_b_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, seq_len, E, TOTAL_FILTERS, C)
    out += emb.astype("<f4").tobytes()
    for wi in range(len(FILTER_WIDTHS)):
        out += conv_w[wi].astype("<f4").tobytes()
        out += conv_b[wi].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N */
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

#define SEQ_LEN 16
#define E 32
#define NUM_FILTERS 64
#define FILTER_WIDTHS_0 3
#define FILTER_WIDTHS_1 4
#define FILTER_WIDTHS_2 5
#define TOTAL_FILTERS (NUM_FILTERS * 3)
#define CLASSES 65
#define MAGIC 0x434E4E31

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int seq_len = hd[1], emb_dim = hd[2], total_filters = hd[3], classes = hd[4];
    if (seq_len != SEQ_LEN || emb_dim != E || total_filters != TOTAL_FILTERS || classes != CLASSES) {
        fprintf(stderr, "weights dims mismatch\n"); return 3;
    }
    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *conv_w[3];
    const float *conv_b[3];
    int widths[3] = {FILTER_WIDTHS_0, FILTER_WIDTHS_1, FILTER_WIDTHS_2};
    for (int wi = 0; wi < 3; wi++) {
        conv_w[wi] = p; p += NUM_FILTERS * widths[wi] * E;
        conv_b[wi] = p; p += NUM_FILTERS;
    }
    const float *W_out = p; p += TOTAL_FILTERS * CLASSES;
    const float *b_out = p; p += CLASSES;
    if ((char *)p - (char *)hd != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_x = malloc(SEQ_LEN * E * sizeof(float));
    float *conv_out = malloc((SEQ_LEN - FILTER_WIDTHS_0 + 1) * NUM_FILTERS * sizeof(float)); // max needed
    float *pooled = malloc(TOTAL_FILTERS * sizeof(float));
    float *logits = malloc(CLASSES * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != SEQ_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, SEQ_LEN); return 3; }

        // Embedding lookup
        for (int t = 0; t < SEQ_LEN; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(emb_x + t * E, e, E * sizeof(float));
        }

        // Convolution + ReLU + max pool
        int pooled_idx = 0;
        for (int wi = 0; wi < 3; wi++) {
            int w = widths[wi];
            int num_pos = SEQ_LEN - w + 1;
            for (int f = 0; f < NUM_FILTERS; f++) {
                float max_val = -1e30f;
                for (int p = 0; p < num_pos; p++) {
                    float sum = conv_b[wi][f];
                    for (int u = 0; u < w; u++) {
                        const float *win = emb_x + (p + u) * E;
                        const float *wgt = conv_w[wi] + (f * w + u) * E;
                        for (int d = 0; d < E; d++) sum += win[d] * wgt[d];
                    }
                    if (sum > 0 && sum > max_val) max_val = sum;
                }
                if (max_val < 0) max_val = 0;
                pooled[pooled_idx++] = max_val;
            }
        }

        // Linear layer
        for (int c = 0; c < CLASSES; c++) {
            float sum = b_out[c];
            for (int f = 0; f < TOTAL_FILTERS; f++) sum += pooled[f] * W_out[f * CLASSES + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < CLASSES; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_x); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```