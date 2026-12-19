```hypothesis
Family: label-conv1d (1D convolution on per-position byte embeddings).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D conv detects efficiently; embeddings capture per-position byte statistics like the linear baseline. Tiny model (E=4, K=8, L=5) adds ~10K ops/item.
Failure: If dev accuracy ≤ label-linear, or CPU cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

E = 4
K = 8
L = 5
PAD = (L - 1) // 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    emb = rng.normal(0, 1.0 / math.sqrt(256), (d, 256, E)).astype(np.float32)
    W_conv = rng.normal(0, math.sqrt(2.0 / (E * L)), (K, E, L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        b = X_batch.shape[0]
        seq = emb[np.arange(d), X_batch]  # (b, d, E)
        seq_pad = np.pad(seq, ((0,0), (PAD, PAD), (0,0)), mode='constant')
        conv_out = np.zeros((b, d, K), np.float32)
        for k in range(K):
            for l in range(L):
                conv_out[:, :, k] += np.dot(seq_pad[:, l:l+d, :], W_conv[k, :, l])
        conv_out += b_conv
        hidden = np.maximum(conv_out, 0)
        pooled = hidden.max(axis=1)
        logits = pooled @ W_lin + b_lin
        return logits, hidden, pooled, seq, seq_pad

    def softmax_grad(logits, y_batch):
        b = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return probs / b

    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            b = len(idx)

            logits, hidden, pooled, seq, seq_pad = forward(X_batch)
            grad_logits = softmax_grad(logits, y_batch)

            grad_W_lin = pooled.T @ grad_logits
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T

            grad_hidden = np.zeros_like(hidden)
            max_pos = hidden.argmax(axis=1)
            for i in range(b):
                for k in range(K):
                    grad_hidden[i, max_pos[i, k], k] = grad_pooled[i, k]

            grad_conv = grad_hidden * (hidden > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_seq_pad = np.zeros_like(seq_pad)

            for k in range(K):
                grad_b_conv[k] = grad_conv[:, :, k].sum()
                for l in range(L):
                    grad_W_conv[k, :, l] = np.dot(seq_pad[:, l:l+d, :].T, grad_conv[:, :, k])
                    grad_seq_pad[:, l:l+d, :] += np.outer(grad_conv[:, :, k], W_conv[k, :, l])

            grad_seq = grad_seq_pad[:, PAD:PAD+d, :]
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], X_batch[:, j], grad_seq[:, j, :])

            grad_emb += L2 * emb
            grad_W_conv += L2 * W_conv
            grad_W_lin += L2 * W_lin

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x54434E31
    out = struct.pack("<iiiiii", magic, d, E, K, L, C)
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], L = hd[4], C = hd[5];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = (L - 1) / 2;

    long expected = 24
        + (long)d * 256 * E * 4
        + (long)K * E * L * 4
        + (long)K * 4
        + (long)K * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + (long)d * 256 * E;
    const float *b_conv = W_conv + (long)K * E * L;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = seq + (long)j * E;
            for (int e = 0; e < E; e++) dst[e] = src[e];
        }

        for (int k_idx = 0; k_idx < K; k_idx++) {
            float bias = b_conv[k_idx];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int l = 0; l < L; l++) {
                    int jj = j + l - PAD;
                    if (jj >= 0 && jj < d) {
                        for (int e = 0; e < E; e++) {
                            float w_val = W_conv[((long)k_idx * E + e) * L + l];
                            sum += seq[(long)jj * E + e] * w_val;
                        }
                    }
                }
                conv_out[(long)j * K + k_idx] = sum;
            }
        }

        for (int k_idx = 0; k_idx < K; k_idx++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[(long)j * K + k_idx];
                if (v > 0 && v > maxv) maxv = v;
            }
            if (maxv < 0) maxv = 0.0f;
            pooled[k_idx] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int k_idx = 0; k_idx < K; k_idx++) {
                sum += pooled[k_idx] * W_lin[(long)k_idx * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```