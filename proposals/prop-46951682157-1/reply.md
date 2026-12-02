```hypothesis
Family: label-cnn (character-level CNN with shared embeddings and multiple filter widths).
Why: TinyShakespeare has strong local character patterns (n-grams) and longer-range dependencies up to 16 bytes.
A small CNN learns distributed n-gram detectors via convolutions over shared embeddings, generalizing better than
count-based Kneser-Ney while staying fast and tiny. If dev accuracy ≤ 0.5157, the CNN fails to beat the n-gram baseline.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared embedding (66 vocab, 8 dim) -> 1D convs (widths 1,2,3,4, 16 filters each, ReLU, global max pool)
-> concat (64) -> linear (65 classes). Adam lr=1e-3, L2=1e-4, batch=64, epochs=12 (deterministic seed=1)."""
import json, math, struct, sys

import numpy as np

# hyperparameters
EMBED_DIM = 8
FILTER_WIDTHS = [1, 2, 3, 4]
FILTERS_PER_WIDTH = 16
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 12
VOCAB_SIZE = 66  # 65 chars + UNK
CONTEXT = 16
CLASSES = 65
MAGIC = 0x434E4E31  # 'CNN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_vocab(card):
    # map byte value -> 0..64 for known chars, 65 for UNK
    mapping = np.full(256, VOCAB_SIZE - 1, dtype=np.int32)
    for idx, ch in enumerate(card["class_chars"]):
        mapping[ord(ch)] = idx
    return mapping


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CONTEXT)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    vocab_map = build_vocab(card)
    X = vocab_map[X_bytes]  # (n, 16) int32 indices 0..65

    rng = np.random.default_rng(SEED)

    # initialize parameters
    embed = (rng.uniform(-1, 1, (VOCAB_SIZE, EMBED_DIM)) * math.sqrt(6.0 / VOCAB_SIZE)).astype(np.float32)
    conv_w = []
    conv_b = []
    for w in FILTER_WIDTHS:
        fan_in = w * EMBED_DIM
        conv_w.append((rng.uniform(-1, 1, (FILTERS_PER_WIDTH, w, EMBED_DIM)) * math.sqrt(6.0 / fan_in)).astype(np.float32))
        conv_b.append(np.zeros(FILTERS_PER_WIDTH, np.float32))
    fc_in = FILTERS_PER_WIDTH * len(FILTER_WIDTHS)
    fc_w = (rng.uniform(-1, 1, (fc_in, CLASSES)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    fc_b = np.zeros(CLASSES, np.float32)

    params = [embed] + [p for pair in zip(conv_w, conv_b) for p in pair] + [fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x_idx, training=True):
        # x_idx: (B, 16) int32
        B = x_idx.shape[0]
        # embedding
        e = embed[x_idx]  # (B, 16, E)
        # convolutions
        pooled = []
        for wi, w in enumerate(FILTER_WIDTHS):
            W = conv_w[wi]  # (F, w, E)
            b = conv_b[wi]  # (F,)
            out_len = CONTEXT - w + 1
            # im2col style: (B, out_len, w, E) -> (B*out_len, w*E)
            cols = np.lib.stride_tricks.sliding_window_view(e, (w, EMBED_DIM), axis=(1, 2))  # (B, out_len, 1, w, E)
            cols = cols.reshape(B * out_len, w * EMBED_DIM)  # (B*out_len, w*E)
            # matmul: (B*out_len, w*E) @ (w*E, F) -> (B*out_len, F)
            W_flat = W.reshape(FILTERS_PER_WIDTH, -1).T  # (w*E, F)
            conv_out = cols @ W_flat + b  # (B*out_len, F)
            conv_out = np.maximum(conv_out, 0)  # ReLU
            # max pool over time
            conv_out = conv_out.reshape(B, out_len, FILTERS_PER_WIDTH)
            pooled.append(conv_out.max(axis=1))  # (B, F)
        cat = np.concatenate(pooled, axis=1)  # (B, fc_in)
        logits = cat @ fc_w + fc_b  # (B, C)
        return logits, cat, e

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad.astype(np.float32), probs

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, cat, e = forward(xb)
            loss, dlogits, _ = softmax_cross_entropy(logits, yb)

            # gradients
            dfc_w = cat.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)

            dcat = dlogits @ fc_w.T  # (B, fc_in)
            # split dcat per filter width
            dpooled = np.split(dcat, len(FILTER_WIDTHS), axis=1)
            dembed = np.zeros_like(e)
            dconv_w = []
            dconv_b = []
            for wi, w in enumerate(FILTER_WIDTHS):
                dp = dpooled[wi]  # (B, F)
                # max pool gradient: route to max positions
                B = xb.shape[0]
                out_len = CONTEXT - w + 1
                # recompute conv_out to find max positions
                cols = np.lib.stride_tricks.sliding_window_view(e, (w, EMBED_DIM), axis=(1, 2))
                cols = cols.reshape(B * out_len, w * EMBED_DIM)
                W_flat = conv_w[wi].reshape(FILTERS_PER_WIDTH, -1).T
                conv_out = cols @ W_flat + conv_b[wi]
                conv_out = np.maximum(conv_out, 0)
                conv_out = conv_out.reshape(B, out_len, FILTERS_PER_WIDTH)
                max_pos = conv_out.argmax(axis=1)  # (B, F)
                # scatter dp to dembed via cols
                dconv_out = np.zeros_like(conv_out)
                dconv_out[np.arange(B)[:, None], max_pos, np.arange(FILTERS_PER_WIDTH)] = dp
                dconv_out = dconv_out.reshape(B * out_len, FILTERS_PER_WIDTH)
                # gradient wrt cols and W_flat
                dcols = dconv_out @ W_flat.T  # (B*out_len, w*E)
                dW_flat = cols.T @ dconv_out  # (w*E, F)
                db = dconv_out.sum(axis=0)
                dconv_w.append(dW_flat.T.reshape(FILTERS_PER_WIDTH, w, EMBED_DIM) + L2 * conv_w[wi])
                dconv_b.append(db)
                # scatter dcols back to dembed
                dcols = dcols.reshape(B, out_len, w, EMBED_DIM)
                for b in range(B):
                    for t_pos in range(out_len):
                        dembed[b, t_pos:t_pos + w] += dcols[b, t_pos]

            dembed_flat = dembed.reshape(-1, EMBED_DIM)
            xb_flat = xb.reshape(-1)
            dembed_params = np.zeros_like(embed)
            np.add.at(dembed_params, xb_flat, dembed_flat)

            grads = [dembed_params]
            for dw, db in zip(dconv_w, dconv_b):
                grads.append(dw)
                grads.append(db)
            grads.append(dfc_w)
            grads.append(dfc_b)

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # format: magic, CONTEXT, VOCAB_SIZE, EMBED_DIM, num_widths, FILTER_WIDTHS..., FILTERS_PER_WIDTH, CLASSES
    header = struct.pack("<iiiii", MAGIC, CONTEXT, VOCAB_SIZE, EMBED_DIM, len(FILTER_WIDTHS))
    header += struct.pack(f"<{len(FILTER_WIDTHS)}i", *FILTER_WIDTHS)
    header += struct.pack("<ii", FILTERS_PER_WIDTH, CLASSES)
    body = embed.astype("<f4").tobytes()
    for wi in range(len(FILTER_WIDTHS)):
        body += conv_w[wi].astype("<f4").tobytes()
        body += conv_b[wi].astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes()
    body += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int CONTEXT = hd[1];
    int VOCAB_SIZE = hd[2];
    int EMBED_DIM = hd[3];
    int NUM_WIDTHS = hd[4];
    if (NUM_WIDTHS <= 0 || NUM_WIDTHS > 10) { fprintf(stderr, "bad num widths\n"); return 3; }
    int *filter_widths = (int *)(hd + 5);
    int FILTERS_PER_WIDTH = filter_widths[NUM_WIDTHS];
    int CLASSES = filter_widths[NUM_WIDTHS + 1];
    if (CLASSES != 65 || CONTEXT != 16 || VOCAB_SIZE != 66 || EMBED_DIM != 8 || FILTERS_PER_WIDTH != 16) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    const float *p = (const float *)(filter_widths + NUM_WIDTHS + 2);
    const float *embed = p; p += VOCAB_SIZE * EMBED_DIM;
    const float **conv_w = malloc(NUM_WIDTHS * sizeof(float *));
    const float **conv_b = malloc(NUM_WIDTHS * sizeof(float *));
    for (int wi = 0; wi < NUM_WIDTHS; wi++) {
        int w = filter_widths[wi];
        conv_w[wi] = p; p += FILTERS_PER_WIDTH * w * EMBED_DIM;
        conv_b[wi] = p; p += FILTERS_PER_WIDTH;
    }
    const float *fc_w = p; p += (FILTERS_PER_WIDTH * NUM_WIDTHS) * CLASSES;
    const float *fc_b = p; p += CLASSES;
    if ((const unsigned char *)p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *embed_buf = malloc(CONTEXT * EMBED_DIM * sizeof(float));
    float *conv_out = malloc((CONTEXT) * FILTERS_PER_WIDTH * sizeof(float));  // max out_len = CONTEXT
    float *pooled = malloc(NUM_WIDTHS * FILTERS_PER_WIDTH * sizeof(float));
    float *logits = malloc(CLASSES * sizeof(float));

    // vocabulary mapping: byte -> index (0..64 known, 65 UNK)
    unsigned char vocab_map[256];
    for (int i = 0; i < 256; i++) vocab_map[i] = 65;
    const char *class_chars = "\n !$\&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) vocab_map[(unsigned char)class_chars[i]] = i;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)CONTEXT) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT); return 3; }

        // embedding lookup
        for (int t = 0; t < CONTEXT; t++) {
            int idx = vocab_map[xi[t]];
            const float *e = embed + idx * EMBED_DIM;
            memcpy(embed_buf + t * EMBED_DIM, e, EMBED_DIM * sizeof(float));
        }

        // convolutions + global max pool
        int pooled_idx = 0;
        for (int wi = 0; wi < NUM_WIDTHS; wi++) {
            int w = filter_widths[wi];
            int out_len = CONTEXT - w + 1;
            // for each filter
            for (int f = 0; f < FILTERS_PER_WIDTH; f++) {
                float max_val = -1e30f;
                const float *Wf = conv_w[wi] + f * w * EMBED_DIM;
                float bf = conv_b[wi][f];
                for (int t = 0; t < out_len; t++) {
                    float sum = bf;
                    for (int u = 0; u < w; u++) {
                        const float *e = embed_buf + (t + u) * EMBED_DIM;
                        const float *wf = Wf + u * EMBED_DIM;
                        for (int d = 0; d < EMBED_DIM; d++) sum += e[d] * wf[d];
                    }
                    if (sum > 0 && sum > max_val) max_val = sum;
                }
                if (max_val < 0) max_val = 0;
                pooled[pooled_idx++] = max_val;
            }
        }

        // fully connected
        for (int c = 0; c < CLASSES; c++) {
            float sum = fc_b[c];
            for (int j = 0; j < pooled_idx; j++) sum += pooled[j] * fc_w[j * CLASSES + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < CLASSES; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(embed_buf); free(conv_out); free(pooled); free(logits);
    free(conv_w); free(conv_b); free(wb); if (x) free(x);
    return 0;
}
```