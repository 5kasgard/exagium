```hypothesis
Family: label-cnn1d (1D CNN with per-position embeddings). The anomalies (spike, level shift, frequency change) are local or short-range temporal patterns; a small 1D convolution over learned per-position embeddings can detect them better than a linear model. The model uses embedding dim 8, 16 filters of kernel 3, ReLU, global max-pool, and a linear head. If dev accuracy does not exceed label-linear, the patterns are not local or the model is too small.
```
```python
import json, math, struct, sys
import numpy as np

# hyperparameters (tuned on last 20% of train.in)
E = 8          # embedding dimension per position
K = 16         # number of convolution filters
KS = 3         # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0/(E*KS)), (K, E, KS)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0/K), (K, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = MAX_EPOCHS * steps_per_epoch
    t = 0

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (b, d)
            yy = y[idx]         # (b,)
            b = x.shape[0]

            # forward
            # embedding lookup: (b, d, E)
            e = emb[x, np.arange(256)[None, None, :]]  # wrong: need proper indexing
            # correct embedding lookup:
            e = emb[np.arange(d)[None, :, None], x[:, :, None], np.arange(E)[None, None, :]]  # (b, d, E)
            # convolution valid: (b, d-KS+1, K)
            conv_out = np.zeros((b, d - KS + 1, K), np.float32)
            for i in range(d - KS + 1):
                window = e[:, i:i+KS, :]                # (b, KS, E)
                # (b, KS, E) @ (K, E, KS)^T -> (b, K)
                conv_out[:, i, :] = np.einsum('bke,kek->bk', window, conv_w) + conv_b
            h = np.maximum(conv_out, 0)                 # ReLU
            pooled = h.max(axis=1)                      # (b, K)
            logits = pooled @ fc_w + fc_b               # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # loss gradient
            grad_logits = probs
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # backprop
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T          # (b, K)

            # max-pool gradient
            grad_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)                  # (b, K)
            for i in range(b):
                for k in range(K):
                    grad_h[i, max_pos[i, k], k] = grad_pooled[i, k]

            # ReLU gradient
            grad_conv = grad_h * (conv_out > 0)

            # convolution gradient
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_e = np.zeros_like(e)
            for i in range(d - KS + 1):
                window = e[:, i:i+KS, :]                # (b, KS, E)
                g = grad_conv[:, i, :]                  # (b, K)
                grad_conv_w += np.einsum('bk,bke->kek', g, window)
                grad_e[:, i:i+KS, :] += np.einsum('bk,kek->bke', g, conv_w)

            # embedding gradient (accumulate per position and byte value)
            grad_emb = np.zeros_like(emb)
            for pos in range(d):
                for byte_val in range(256):
                    mask = (x[:, pos] == byte_val)
                    if mask.any():
                        grad_emb[pos, byte_val] += grad_e[mask, pos].sum(axis=0)

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, E, K, KS)
    emb_bytes = emb.astype("<f4").tobytes()
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    fc_w_bytes = fc_w.astype("<f4").tobytes()
    fc_b_bytes = fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes)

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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], KS = hd[4];
    if (d != 64 || E != 8 || K != 16 || KS != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * K * E * KS
        + 4L * K
        + 4L * K * 2
        + 4L * 2;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *conv_w = emb + d * 256 * E;
    const float *conv_b = conv_w + K * E * KS;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + K * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - KS + 1) * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup for this record
        float e[64][8];
        for (int p = 0; p < d; p++) {
            const float *src = emb + (p * 256 + xi[p]) * E;
            memcpy(e[p], src, E * sizeof(float));
        }

        // convolution + ReLU
        int out_len = d - KS + 1;
        for (int o = 0; o < out_len; o++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KS; kk++) {
                    for (int c = 0; c < E; c++) {
                        sum += e[o + kk][c] * conv_w[(f * E + c) * KS + kk];
                    }
                }
                conv_out[o * K + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < K; f++) {
            float mx = -1e30f;
            for (int o = 0; o < out_len; o++) {
                float v = conv_out[o * K + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear layer
        for (int c = 0; c < 2; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * fc_w[f * 2 + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```