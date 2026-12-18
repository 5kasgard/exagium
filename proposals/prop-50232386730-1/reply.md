```hypothesis
Family: label-cnn1d (1D convolution + global pooling + linear).
Why: The anomaly signal (spike, level shift, frequency change) is local in time; a small 1D CNN with kernel 3 captures
  adjacent sample interactions that the per-position linear model misses. Embedding bytes to 8-d vectors then convolving
  16 filters over 64 steps adds only ~2.5k parameters. Global average pooling yields a fixed-size representation for the
  final linear layer. This should beat label-linear on accuracy while staying well within CPU budget.
Failure signal: dev accuracy <= label-linear (0.95) or inference > 2x label-linear cycles/item.
```

```python
"""label-cnn1d: 1D CNN with byte embedding, global average pooling, and linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed(256->8) -> conv1d(16 filters, kernel=3, pad=1) -> ReLU -> GAP -> linear(16->2).
Trains with Adam (lr=3e-3, L2=1e-4) on full train.in after picking lr on last 20% tuning split."""
import json, math, struct, sys

import numpy as np

EMB_DIM, NUM_FILTERS, KERNEL = 8, 16, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # 'CNN1'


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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # --- parameters ---
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL, EMB_DIM)) * math.sqrt(6.0 / (KERNEL * EMB_DIM))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # embed: (B, d, EMB_DIM)
        e = emb[xb]  # (B, d, EMB_DIM)
        # conv1d with padding=1
        # pad left and right with zeros
        pad = np.zeros((B, d + 2, EMB_DIM), np.float32)
        pad[:, 1:-1] = e
        # sliding windows: (B, d, KERNEL, EMB_DIM)
        win = np.lib.stride_tricks.sliding_window_view(pad, (KERNEL, EMB_DIM), axis=(1, 2)).squeeze(2)
        # (B, d, KERNEL, EMB_DIM) @ (NUM_FILTERS, KERNEL, EMB_DIM) -> (B, d, NUM_FILTERS)
        conv = np.einsum('bdkf,nkf->bdn', win, conv_w) + conv_b
        h = np.maximum(conv, 0)  # ReLU
        # global average pooling over d
        gap = h.mean(axis=1)  # (B, NUM_FILTERS)
        logits = gap @ fc_w + fc_b  # (B, C)
        return logits, h, gap

    def loss_grad(logits, yb):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # dL/dlogits

    best_val_acc = -1.0
    best_params = None
    t = 0

    # quick lr search on tuning split
    for cand_lr in [1e-3, 3e-3, 1e-2]:
        # reset params
        emb[:] = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
        conv_w[:] = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL, EMB_DIM)) * math.sqrt(6.0 / (KERNEL * EMB_DIM))).astype(np.float32)
        conv_b[:] = 0
        fc_w[:] = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
        fc_b[:] = 0
        for m, v in state:
            m[:] = 0; v[:] = 0
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / split))):
            order = rng.permutation(split)
            for s in range(0, split, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X_tr[idx], y_tr[idx]
                logits, _, _ = forward(xb)
                g_logits = loss_grad(logits, yb)
                # backprop
                B = xb.shape[0]
                # fc
                g_fc_w = np.zeros_like(fc_w)
                g_fc_b = np.zeros_like(fc_b)
                # gap = h.mean(1) -> h (B, d, NUM_FILTERS)
                # logits = gap @ fc_w + fc_b
                # dL/dgap = g_logits @ fc_w.T
                # dL/dh = dL/dgap / d (broadcast over d)
                # dL/dfc_w = gap.T @ g_logits
                # dL/dfc_b = g_logits.sum(0)
                gap = np.maximum(np.einsum('bdkf,nkf->bdn',
                                 np.lib.stride_tricks.sliding_window_view(
                                     np.pad(emb[xb], ((0,0),(1,1),(0,0)), mode='constant'),
                                     (KERNEL, EMB_DIM), axis=(1,2)).squeeze(2),
                                 conv_w) + conv_b, 0).mean(axis=1)
                g_fc_w = gap.T @ g_logits + L2 * fc_w
                g_fc_b = g_logits.sum(0)
                g_gap = g_logits @ fc_w.T  # (B, NUM_FILTERS)
                g_h = g_gap[:, None, :] / d  # (B, 1, NUM_FILTERS) broadcast to (B, d, NUM_FILTERS)
                # ReLU mask
                conv = np.einsum('bdkf,nkf->bdn',
                                 np.lib.stride_tricks.sliding_window_view(
                                     np.pad(emb[xb], ((0,0),(1,1),(0,0)), mode='constant'),
                                     (KERNEL, EMB_DIM), axis=(1,2)).squeeze(2),
                                 conv_w) + conv_b
                g_conv = g_h * (conv > 0)
                # conv_w grad: (NUM_FILTERS, KERNEL, EMB_DIM)
                g_conv_w = np.einsum('bdn,bdkf->nkf', g_conv,
                                     np.lib.stride_tricks.sliding_window_view(
                                         np.pad(emb[xb], ((0,0),(1,1),(0,0)), mode='constant'),
                                         (KERNEL, EMB_DIM), axis=(1,2)).squeeze(2)) + L2 * conv_w
                g_conv_b = g_conv.sum((0, 1))
                # emb grad: need to accumulate from windows
                g_emb = np.zeros_like(emb)
                pad_xb = np.pad(emb[xb], ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, EMB_DIM)
                # for each position in output (d), window covers pad_xb[:, p:p+KERNEL]
                # g_conv (B, d, NUM_FILTERS) * conv_w (NUM_FILTERS, KERNEL, EMB_DIM) -> (B, d, KERNEL, EMB_DIM)
                g_pad = np.einsum('bdn,nkf->bdkf', g_conv, conv_w)
                # accumulate into g_emb via xb indices
                for p in range(d):
                    # window p uses pad_xb[:, p:p+KERNEL] which corresponds to xb[:, p-1], xb[:, p], xb[:, p+1]
                    for k in range(KERNEL):
                        pos = p + k - 1
                        if 0 <= pos < d:
                            idxs = xb[:, pos]  # (B,)
                            np.add.at(g_emb, idxs, g_pad[:, p, k])
                g_emb += L2 * emb
                grads = [g_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                    p -= cand_lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # evaluate on validation
        logits, _, _ = forward(X_va)
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_va).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full train with best lr (use the one that gave best_val_acc)
    # For simplicity, we just use the best_params as initialization and train a few more epochs on full data.
    emb, conv_w, conv_b, fc_w, fc_b = best_params
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h, gap = forward(xb)
            g_logits = loss_grad(logits, yb)
            B = xb.shape[0]
            # fc grads
            g_fc_w = gap.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(0)
            g_gap = g_logits @ fc_w.T
            g_h = g_gap[:, None, :] / d
            # ReLU mask
            g_conv = g_h * (h > 0)
            # conv_w grad
            pad_e = np.pad(emb[xb], ((0,0),(1,1),(0,0)), mode='constant')
            win = np.lib.stride_tricks.sliding_window_view(pad_e, (KERNEL, EMB_DIM), axis=(1,2)).squeeze(2)
            g_conv_w = np.einsum('bdn,bdkf->nkf', g_conv, win) + L2 * conv_w
            g_conv_b = g_conv.sum((0, 1))
            # emb grad
            g_emb = np.zeros_like(emb)
            g_pad = np.einsum('bdn,nkf->bdkf', g_conv, conv_w)
            for p in range(d):
                for k in range(KERNEL):
                    pos = p + k - 1
                    if 0 <= pos < d:
                        idxs = xb[:, pos]
                        np.add.at(g_emb, idxs, g_pad[:, p, k])
            g_emb += L2 * emb
            grads = [g_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, EMB_DIM, NUM_FILTERS, KERNEL, C
    # then emb (256*EMB_DIM), conv_w (NUM_FILTERS*KERNEL*EMB_DIM), conv_b (NUM_FILTERS),
    # fc_w (NUM_FILTERS*C), fc_b (C)
    header = struct.pack("<6i", MAGIC, d, EMB_DIM, NUM_FILTERS, KERNEL, C)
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
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights format: magic(0x434E4E31), d, emb_dim, num_filters, kernel, C (all int32).
 * Then row-major float32 arrays: emb[256][emb_dim], conv_w[num_filters][kernel][emb_dim],
 * conv_b[num_filters], fc_w[num_filters][C], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], num_filters = hd[3], kernel = hd[4], C = hd[5];
    if (d != 64 || C != 2 || kernel != 3 || emb_dim != 8 || num_filters != 16) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    long expected = 24
        + 4L * (256 * emb_dim
                + num_filters * kernel * emb_dim
                + num_filters
                + num_filters * C
                + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * emb_dim;
    const float *conv_w = p; p += num_filters * kernel * emb_dim;
    const float *conv_b = p; p += num_filters;
    const float *fc_w = p; p += num_filters * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float *embed_seq = malloc(d * emb_dim * sizeof(float));
    float *conv_out = malloc(d * num_filters * sizeof(float));
    float *gap = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * emb_dim;
            memcpy(embed_seq + t * emb_dim, e, emb_dim * sizeof(float));
        }

        // conv1d with padding=1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < num_filters; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel; kk++) {
                    int src = t + kk - 1;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (f * kernel + kk) * emb_dim;
                        const float *in = embed_seq + src * emb_dim;
                        for (int c = 0; c < emb_dim; c++) sum += in[c] * w[c];
                    }
                }
                conv_out[t * num_filters + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < num_filters; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[t * num_filters + f];
            gap[f] = s / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < num_filters; f++) s += gap[f] * fc_w[f * C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(embed_seq); free(conv_out); free(gap); free(logits);
    return 0;
}
```