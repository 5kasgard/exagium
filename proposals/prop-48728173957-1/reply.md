```hypothesis
We propose a character-level CNN family ("label-char-cnn") that uses shared byte embeddings, multiple 1D convolutional filters of varying widths, max-over-time pooling, and a two-layer MLP. This architecture captures local n-gram features of different lengths and combines them non-linearly, which should outperform Kneser-Ney's fixed-order interpolation by learning distributed representations and longer-range dependencies. If dev accuracy does not exceed 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
EMBED_DIM = 64
FILTER_WIDTHS = [3, 5, 7]
NUM_FILTERS = 128
HIDDEN_SIZE = 128
L2 = 1e-5
VAL_SPLIT = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    val_size = int(n * VAL_SPLIT)
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    rng = np.random.default_rng(SEED)
    # embeddings
    E = EMBED_DIM
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    # conv weights
    conv_w = []
    conv_b = []
    for w in FILTER_WIDTHS:
        conv_w.append(rng.normal(0, math.sqrt(2.0 / (w * E)), (w * E, NUM_FILTERS)).astype(np.float32))
        conv_b.append(np.zeros(NUM_FILTERS, np.float32))
    # fc1
    total_filters = len(FILTER_WIDTHS) * NUM_FILTERS
    fc1_w = rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, HIDDEN_SIZE)).astype(np.float32)
    fc1_b = np.zeros(HIDDEN_SIZE, np.float32)
    # fc2
    fc2_w = rng.normal(0, math.sqrt(2.0 / HIDDEN_SIZE), (HIDDEN_SIZE, C)).astype(np.float32)
    fc2_b = np.zeros(C, np.float32)

    params = [emb] + conv_w + conv_b + [fc1_w, fc1_b, fc2_w, fc2_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(batch_x, training=True):
        B = batch_x.shape[0]
        # embed
        x_emb = emb[batch_x.reshape(-1)].reshape(B, d, E)  # (B, d, E)
        # conv + maxpool
        pool_out = []
        for idx, w in enumerate(FILTER_WIDTHS):
            L = d - w + 1
            # im2col: (B, L, w*E)
            patches = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1,2)).reshape(B, L, w*E)
            # conv
            out = patches @ conv_w[idx] + conv_b[idx]  # (B, L, NUM_FILTERS)
            out = np.maximum(out, 0)
            # max over time
            pool_out.append(out.max(axis=1))  # (B, NUM_FILTERS)
        x = np.concatenate(pool_out, axis=1)  # (B, total_filters)
        # fc1
        h = x @ fc1_w + fc1_b
        h = np.maximum(h, 0)
        # fc2
        logits = h @ fc2_w + fc2_b
        return logits, (x_emb, h, x)  # cache for backward

    def backward(batch_x, batch_y, cache, grad_logits):
        x_emb, h, x = cache
        B = batch_x.shape[0]
        # fc2
        grad_fc2_w = h.T @ grad_logits
        grad_fc2_b = grad_logits.sum(axis=0)
        grad_h = grad_logits @ fc2_w.T
        # fc1 relu
        grad_h[h <= 0] = 0
        grad_fc1_w = x.T @ grad_h
        grad_fc1_b = grad_h.sum(axis=0)
        grad_x = grad_h @ fc1_w.T  # (B, total_filters)
        # split grad_x per filter
        offset = 0
        grad_conv_w = []
        grad_conv_b = []
        grad_emb = np.zeros_like(emb)
        for idx, w in enumerate(FILTER_WIDTHS):
            L = d - w + 1
            grad_pool = grad_x[:, offset:offset+NUM_FILTERS]  # (B, NUM_FILTERS)
            offset += NUM_FILTERS
            # maxpool backward: need argmax positions
            # recompute conv output to get argmax
            patches = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1,2)).reshape(B, L, w*E)
            conv_out = patches @ conv_w[idx] + conv_b[idx]
            conv_out = np.maximum(conv_out, 0)
            argmax = conv_out.argmax(axis=1)  # (B, NUM_FILTERS)
            # scatter grad_pool to conv_out gradient
            grad_conv = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_conv[b, argmax[b, f], f] = grad_pool[b, f]
            # relu backward
            grad_conv[conv_out <= 0] = 0
            # conv backward
            grad_conv_w.append(patches.transpose(0,2,1).reshape(B, w*E, L) @ grad_conv.reshape(B, L, NUM_FILTERS)).sum(axis=0)
            grad_conv_b.append(grad_conv.sum(axis=(0,1)))
            # patches gradient -> emb gradient
            grad_patches = grad_conv @ conv_w[idx].T  # (B, L, w*E)
            grad_patches = grad_patches.reshape(B, L, w, E)
            # accumulate into emb gradient via scatter_add
            # we'll use a loop over positions (slow but okay for small d)
            for b in range(B):
                for i in range(L):
                    for j in range(w):
                        pos = batch_x[b, i+j]
                        grad_emb[pos] += grad_patches[b, i, j]
        # L2 regularization gradients
        grad_fc2_w += L2 * fc2_w
        grad_fc2_b += L2 * fc2_b
        grad_fc1_w += L2 * fc1_w
        grad_fc1_b += L2 * fc1_b
        for i in range(len(conv_w)):
            grad_conv_w[i] += L2 * conv_w[i]
            grad_conv_b[i] += L2 * conv_b[i]
        grad_emb += L2 * emb
        return [grad_emb] + grad_conv_w + grad_conv_b + [grad_fc1_w, grad_fc1_b, grad_fc2_w, grad_fc2_b]

    best_val_acc = 0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_X))
        for s in range(0, len(train_X), BATCH):
            idx = order[s:s+BATCH]
            bx, by = train_X[idx], train_y[idx]
            logits, cache = forward(bx)
            loss, grad_logits = softmax_cross_entropy(logits, by)
            grads = backward(bx, by, cache, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_logits, _ = forward(val_X)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
        # print(f"epoch {epoch+1} val_acc {val_acc:.4f} best {best_val_acc:.4f}", file=sys.stderr)

    # retrain on full data with best params? We'll just use best_params from validation.
    # But we should retrain on all data. For simplicity, we'll do a few epochs on full data starting from best_params.
    params = best_params
    emb, *rest = params
    conv_w = rest[:len(FILTER_WIDTHS)]
    conv_b = rest[len(FILTER_WIDTHS):2*len(FILTER_WIDTHS)]
    fc1_w, fc1_b, fc2_w, fc2_b = rest[2*len(FILTER_WIDTHS):]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(5):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bx, by = X[idx], y[idx]
            logits, cache = forward(bx)
            loss, grad_logits = softmax_cross_entropy(logits, by)
            grads = backward(bx, by, cache, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic: 0x434E4E43 ('CNN' in little endian? ASCII 'CNN\0' -> 0x004E4E43, we use 0x434E4E43)
    magic = 0x434E4E43
    header = struct.pack("<iiiiii", magic, d, E, len(FILTER_WIDTHS), NUM_FILTERS, HIDDEN_SIZE, C)
    # filter widths
    fw_bytes = struct.pack(f"<{len(FILTER_WIDTHS)}i", *FILTER_WIDTHS)
    # embeddings
    emb_bytes = emb.astype("<f4").tobytes()
    # conv weights and biases
    conv_bytes = b""
    for i in range(len(FILTER_WIDTHS)):
        conv_bytes += conv_w[i].astype("<f4").tobytes()
        conv_bytes += conv_b[i].astype("<f4").tobytes()
    # fc1
    fc1_bytes = fc1_w.astype("<f4").tobytes() + fc1_b.astype("<f4").tobytes()
    # fc2
    fc2_bytes = fc2_w.astype("<f4").tobytes() + fc2_b.astype("<f4").tobytes()

    out = header + fw_bytes + emb_bytes + conv_bytes + fc1_bytes + fc2_bytes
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 28 || hd[0] != 0x434E4E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], nfw = hd[3], nfilters = hd[4], hsize = hd[5], C = hd[6];
    if (C < 1 || C > 256 || nfw < 1 || nfw > 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int32_t *fw_ptr = hd + 7;
    int filter_widths[10];
    for (int i = 0; i < nfw; i++) filter_widths[i] = fw_ptr[i];
    float *ptr = (float *)(fw_ptr + nfw);
    float *emb = ptr; ptr += 256 * E;
    float **conv_w = malloc(nfw * sizeof(float*));
    float **conv_b = malloc(nfw * sizeof(float*));
    for (int i = 0; i < nfw; i++) {
        int w = filter_widths[i];
        conv_w[i] = ptr; ptr += w * E * nfilters;
        conv_b[i] = ptr; ptr += nfilters;
    }
    float *fc1_w = ptr; ptr += (nfw * nfilters) * hsize;
    float *fc1_b = ptr; ptr += hsize;
    float *fc2_w = ptr; ptr += hsize * C;
    float *fc2_b = ptr; ptr += C;
    // validate size
    long expected = (unsigned char*)ptr - wbuf;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d) * nfilters * sizeof(float)); // max L = d
    float *pool_out = malloc(nfw * nfilters * sizeof(float));
    float *h = malloc(hsize * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // conv + maxpool
        int pool_idx = 0;
        for (int fi = 0; fi < nfw; fi++) {
            int w = filter_widths[fi];
            int L = d - w + 1;
            for (int l = 0; l < L; l++) {
                for (int f = 0; f < nfilters; f++) {
                    float sum = conv_b[fi][f];
                    for (int jj = 0; jj < w; jj++) {
                        const float *patch = x_emb + (l + jj) * E;
                        const float *kw = conv_w[fi] + (jj * E + f * w * E); // weight layout: [w*E, nfilters] column-major? Actually we stored row-major: (w*E) x nfilters. So index = (jj*E + e)*nfilters + f? Wait: in Python we did patches @ conv_w where patches (B, L, w*E) and conv_w (w*E, nfilters). So conv_w is row-major: index [jj*E + e, f] = conv_w[(jj*E + e)*nfilters + f]. So we need to stride by nfilters.
                        for (int e = 0; e < E; e++) {
                            sum += patch[e] * conv_w[fi][(jj * E + e) * nfilters + f];
                        }
                    }
                    conv_out[l * nfilters + f] = sum > 0 ? sum : 0;
                }
            }
            // max over l
            for (int f = 0; f < nfilters; f++) {
                float maxv = -1e30;
                for (int l = 0; l < L; l++) {
                    float v = conv_out[l * nfilters + f];
                    if (v > maxv) maxv = v;
                }
                pool_out[pool_idx++] = maxv;
            }
        }
        // fc1
        for (int j = 0; j < hsize; j++) {
            float sum = fc1_b[j];
            for (int k = 0; k < nfw * nfilters; k++) {
                sum += pool_out[k] * fc1_w[k * hsize + j];
            }
            h[j] = sum > 0 ? sum : 0;
        }
        // fc2
        for (int c = 0; c < C; c++) {
            float sum = fc2_b[c];
            for (int j = 0; j < hsize; j++) {
                sum += h[j] * fc2_w[j * C + c];
            }
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```