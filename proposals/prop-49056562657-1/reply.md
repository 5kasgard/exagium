```hypothesis
A shallow 1D convolutional network with multiple filter widths (1–5) over learned character embeddings
captures local n-gram statistics of varying lengths, while max-pooling over the 16-byte context gives
position invariance. This should outperform fixed-order Kneser-Ney by learning soft, distributed
representations and sharing strength across similar contexts. Failure would be dev accuracy ≤ 0.51
or inference cost > 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN over character embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Architecture: embed(65→16) → conv1d widths 1..5 (32 filters each, ReLU) → max-pool over 16 positions
→ linear(160→65). Trained with Adam, cross-entropy, L2=1e-4, batch=64, epochs=20.
Weights layout (little-endian):
  magic=0x434E4E31, d=16, emb_dim=16, n_widths=5, widths[5], n_filters=32, C=65
  emb[65*emb_dim], conv_w[sum(widths)*emb_dim*n_filters], conv_b[n_filters*n_widths], fc_w[160*C], fc_b[C]
All float32.
"""
import json, math, struct, sys

import numpy as np

EMB_DIM = 16
FILTER_WIDTHS = [1, 2, 3, 4, 5]
N_FILTERS = 32
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 20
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    assert d == 16

    # map raw byte values to class indices 0..64
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx
    # any unseen byte -> 0 (newline)
    X = np.where(byte_to_class[X_bytes] >= 0, byte_to_class[X_bytes], 0).astype(np.int32)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = rng.normal(0, 0.1, (65, EMB_DIM)).astype(np.float32)
    total_conv_w = sum(w * EMB_DIM * N_FILTERS for w in FILTER_WIDTHS)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMB_DIM * max(FILTER_WIDTHS))), total_conv_w).astype(np.float32)
    conv_b = np.zeros(sum(N_FILTERS for _ in FILTER_WIDTHS), dtype=np.float32)
    fc_in = len(FILTER_WIDTHS) * N_FILTERS  # 5*32=160
    fc_w = rng.normal(0, math.sqrt(2.0 / fc_in), (fc_in, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute conv weight slices
    conv_slices = []
    offset = 0
    for w in FILTER_WIDTHS:
        sz = w * EMB_DIM * N_FILTERS
        conv_slices.append((offset, offset + sz, w))
        offset += sz

    def forward(x_idx, train=True):
        # x_idx: (B, 16) int32
        B = x_idx.shape[0]
        # embedding
        x_emb = emb[x_idx]  # (B, 16, EMB_DIM)
        # convolutions + ReLU + max-pool
        pool_out = []
        c_off = 0
        for off, end, w in conv_slices:
            W = conv_w[off:end].reshape(w, EMB_DIM, N_FILTERS)
            b = conv_b[c_off:c_off + N_FILTERS]
            c_off += N_FILTERS
            # valid convolution: output length = 16 - w + 1
            out_len = 16 - w + 1
            conv_out = np.zeros((B, out_len, N_FILTERS), dtype=np.float32)
            for i in range(out_len):
                window = x_emb[:, i:i+w, :]  # (B, w, EMB_DIM)
                conv_out[:, i, :] = np.einsum('bwe,wef->bf', window, W) + b
            conv_out = np.maximum(conv_out, 0)  # ReLU
            pool_out.append(conv_out.max(axis=1))  # max over time (B, N_FILTERS)
        feat = np.concatenate(pool_out, axis=1)  # (B, 160)
        logits = feat @ fc_w + fc_b  # (B, C)
        return logits, feat

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad.astype(np.float32)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, feat = forward(xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # backward
            grad_fc_w = feat.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)
            grad_feat = grad_logits @ fc_w.T  # (B, 160)

            # backprop through max-pool and conv
            grad_conv_b = np.zeros_like(conv_b)
            grad_conv_w = np.zeros_like(conv_w)
            grad_emb = np.zeros_like(emb)

            c_off = 0
            f_off = 0
            for si, (off, end, w) in enumerate(conv_slices):
                nf = N_FILTERS
                # gradient for this filter group
                grad_group = grad_feat[:, f_off:f_off+nf]  # (B, nf)
                f_off += nf

                # max-pool backward: route gradient to max positions
                # recompute conv_out to find max positions
                x_emb = emb[xb]  # (B, 16, EMB_DIM)
                out_len = 16 - w + 1
                conv_out = np.zeros((xb.shape[0], out_len, nf), dtype=np.float32)
                W = conv_w[off:end].reshape(w, EMB_DIM, nf)
                b = conv_b[c_off:c_off+nf]
                for i in range(out_len):
                    window = x_emb[:, i:i+w, :]
                    conv_out[:, i, :] = np.einsum('bwe,wef->bf', window, W) + b
                relu_mask = (conv_out > 0).astype(np.float32)
                max_pos = conv_out.argmax(axis=1)  # (B, nf)
                grad_pool = np.zeros_like(conv_out)
                for b_idx in range(xb.shape[0]):
                    for f_idx in range(nf):
                        grad_pool[b_idx, max_pos[b_idx, f_idx], f_idx] = grad_group[b_idx, f_idx]
                grad_pool *= relu_mask

                # conv backward
                for i in range(out_len):
                    window = x_emb[:, i:i+w, :]  # (B, w, EMB_DIM)
                    g = grad_pool[:, i, :]  # (B, nf)
                    grad_conv_w[off:end] += np.einsum('bwe,bf->wef', window, g).ravel()
                    grad_conv_b[c_off:c_off+nf] += g.sum(0)
                    # gradient wrt embedding
                    grad_window = np.einsum('bf,wef->bwe', g, W)  # (B, w, EMB_DIM)
                    for wi in range(w):
                        np.add.at(grad_emb, xb[:, i+wi], grad_window[:, wi, :])
                c_off += nf

            grad_emb += L2 * emb
            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    widths_arr = np.array(FILTER_WIDTHS, dtype=np.int32)
    header = struct.pack("<iiiii", MAGIC, d, EMB_DIM, len(FILTER_WIDTHS), N_FILTERS, C)
    header += widths_arr.tobytes()
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: see train.py. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], n_widths = hd[3], n_filters = hd[4], C = hd[5];
    if (d != 16 || C != 65 || n_widths != 5 || n_filters != 32 || emb_dim != 16) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    int widths[5];
    memcpy(widths, hd + 6, 5 * sizeof(int32_t));
    const float *ptr = (const float *)(hd + 6 + 5);

    const float *emb = ptr; ptr += 65 * emb_dim;
    size_t total_conv_w = 0;
    for (int i = 0; i < n_widths; i++) total_conv_w += widths[i] * emb_dim * n_filters;
    const float *conv_w = ptr; ptr += total_conv_w;
    const float *conv_b = ptr; ptr += n_widths * n_filters;
    int fc_in = n_widths * n_filters;  // 160
    const float *fc_w = ptr; ptr += fc_in * C;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(16 * emb_dim * sizeof(float));
    float *conv_out = malloc(16 * n_filters * sizeof(float));  // max length 16
    float *feat = malloc(fc_in * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // embedding lookup
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * emb_dim;
            memcpy(x_emb + t * emb_dim, e, emb_dim * sizeof(float));
        }

        // convolutions + ReLU + max-pool
        int f_off = 0, w_off = 0;
        for (int wi = 0; wi < n_widths; wi++) {
            int w = widths[wi];
            int out_len = 16 - w + 1;
            const float *W = conv_w + w_off;
            const float *b = conv_b + f_off;
            w_off += w * emb_dim * n_filters;
            f_off += n_filters;

            for (int c = 0; c < n_filters; c++) feat[f_off - n_filters + c] = -1e30f;  // max-pool init

            for (int t = 0; t < out_len; t++) {
                for (int c = 0; c < n_filters; c++) {
                    float sum = b[c];
                    for (int u = 0; u < w; u++) {
                        const float *xu = x_emb + (t + u) * emb_dim;
                        const float *Wu = W + (u * emb_dim + c * w * emb_dim);
                        for (int e = 0; e < emb_dim; e++) sum += xu[e] * Wu[e];
                    }
                    if (sum < 0) sum = 0;  // ReLU
                    if (sum > feat[f_off - n_filters + c]) feat[f_off - n_filters + c] = sum;
                }
            }
        }

        // fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < fc_in; f++) sum += feat[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```