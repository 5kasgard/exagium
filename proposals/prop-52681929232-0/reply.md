```hypothesis
Family: label-conv1d. A 1D convolution on learned byte embeddings with positional encodings captures local temporal structure (spikes, level shifts, frequency changes) that a linear model misses. The model is tiny (≈12k parameters) so it trains fast and infers with low CPU cost. If dev accuracy does not exceed label-linear by ≥0.5% or inference cost exceeds 2× label-linear, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E = 8
C_out = 16
KERNEL_SIZE = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    token_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * KERNEL_SIZE)), (C_out, E, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(C_out, np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / C_out), (C_out, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, conv_w, conv_b, linear_w, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        batch_size = X_batch.shape[0]
        tok = token_emb[X_batch]
        seq = tok + pos_emb[np.newaxis, :, :]
        padded = np.zeros((batch_size, d + 2, E), np.float32)
        padded[:, 1:-1, :] = seq
        conv_out = np.zeros((batch_size, d, C_out), np.float32)
        for c in range(C_out):
            for i in range(d):
                window = padded[:, i:i+KERNEL_SIZE, :]
                conv_out[:, i, c] = np.einsum('bke,ek->b', window, conv_w[c])
        conv_out += conv_b
        hidden = np.maximum(conv_out, 0)
        pooled = hidden.mean(axis=1)
        logits = pooled @ linear_w + linear_b
        return logits, hidden, pooled, seq, padded

    def loss_and_grad_logits(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y_batch)), y_batch] -= 1.0
        grad /= len(y_batch)
        return loss, grad

    def backward(grad_logits, hidden, pooled, seq, padded, X_batch):
        batch_size = X_batch.shape[0]
        grad_linear_w = pooled.T @ grad_logits
        grad_linear_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ linear_w.T
        grad_hidden = grad_pooled[:, np.newaxis, :] / hidden.shape[1]
        grad_hidden *= (hidden > 0)

        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        grad_padded = np.zeros_like(padded)

        for c in range(C_out):
            grad_conv_b[c] = grad_hidden[:, :, c].sum()
            for i in range(d):
                window = padded[:, i:i+KERNEL_SIZE, :]
                grad_conv_w[c] += np.einsum('bke,b->ek', window, grad_hidden[:, i, c])
                grad_padded[:, i:i+KERNEL_SIZE, :] += grad_hidden[:, i, c][:, np.newaxis, np.newaxis] * conv_w[c]

        grad_seq = grad_padded[:, 1:-1, :]
        grad_token_emb = np.zeros_like(token_emb)
        for j in range(d):
            np.add.at(grad_token_emb, X_batch[:, j], grad_seq[:, j, :])
        grad_pos_emb = grad_seq.sum(axis=0)

        return [grad_token_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, hidden, pooled, seq, padded = forward(xb)
            _, grad_logits = loss_and_grad_logits(logits, yb)
            grads = backward(grad_logits, hidden, pooled, seq, padded, xb)
            for i, p in enumerate(params):
                if i != 3:
                    grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434F4E56
    header = struct.pack("<6i", magic, d, E, C_out, C, KERNEL_SIZE)
    out = header
    out += token_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C_out = hd[3], C = hd[4], K = hd[5];
    if (C != 2 || K != 3 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = 256L * E + d * E + C_out * E * K + C_out + C_out * C + C;
    if (nw != 24 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *token_emb = (const float *)(hd + 6);
    const float *pos_emb = token_emb + 256 * E;
    const float *conv_w = pos_emb + d * E;
    const float *conv_b = conv_w + C_out * E * K;
    const float *linear_w = conv_b + C_out;
    const float *linear_b = linear_w + C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *seq = malloc(d * E * sizeof(float));
    float *padded = malloc((d + 2) * E * sizeof(float));
    float *conv_out = malloc(d * C_out * sizeof(float));
    float *pooled = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *te = token_emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            float *s = seq + j * E;
            for (int e = 0; e < E; e++) s[e] = te[e] + pe[e];
        }

        memset(padded, 0, (d + 2) * E * sizeof(float));
        memcpy(padded + E, seq, d * E * sizeof(float));

        for (int c = 0; c < C_out; c++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    const float *win = padded + (j + kk) * E;
                    const float *cw = conv_w + (c * E * K + kk * E);
                    for (int e = 0; e < E; e++) sum += win[e] * cw[e];
                }
                conv_out[j * C_out + c] = sum > 0 ? sum : 0;
            }
        }

        for (int c = 0; c < C_out; c++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * C_out + c];
            pooled[c] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int u = 0; u < C_out; u++) sum += pooled[u] * linear_w[u * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[0] > logits[1] ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```