```hypothesis
Family: label-cnn1d. A 1D CNN with shared byte/positional embeddings (E=4), kernel size 3, 16 filters, global max pooling, and a linear head. It captures local temporal patterns (spikes, level shifts, frequency changes) better than the linear model's position-wise sum. If it does not beat label-linear on dev accuracy, it suggests anomalies are not locally detectable or the linear model's per-position scaling already captures them.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
E = 4          # embedding size
K = 3          # kernel size
F = 16         # number of filters
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50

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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    W_pos = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    W_conv = rng.normal(0, 0.01, (K, E, F)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_lin = rng.normal(0, 0.01, (F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_emb, W_pos, W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        batch = X_batch.shape[0]
        emb = W_emb[X_batch] + W_pos  # (batch, d, E)
        pad_emb = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')  # (batch, d+2, E)
        conv_out = np.zeros((batch, d, F), dtype=np.float32)
        for j in range(d):
            window = pad_emb[:, j:j+K, :]  # (batch, K, E)
            conv_out[:, j, :] = np.einsum('bke,kef->bf', window, W_conv) + b_conv
        h = np.maximum(conv_out, 0)
        pooled = np.max(h, axis=1)  # (batch, F)
        logits = pooled @ W_lin + b_lin  # (batch, C)
        return logits, pooled, h, emb, pad_emb

    def loss_and_grad(X_batch, y_batch):
        batch = X_batch.shape[0]
        logits, pooled, h, emb, pad_emb = forward(X_batch)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), y_batch] + 1e-12).mean()
        grad_logits = probs.copy()
        grad_logits[np.arange(batch), y_batch] -= 1.0
        grad_logits /= batch

        grad_W_lin = pooled.T @ grad_logits
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ W_lin.T

        grad_h = np.zeros_like(h)
        max_pos = np.argmax(h, axis=1)
        for b in range(batch):
            for f in range(F):
                grad_h[b, max_pos[b, f], f] = grad_pooled[b, f]
        grad_h[h <= 0] = 0

        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        grad_pad_emb = np.zeros_like(pad_emb)
        for j in range(d):
            window = pad_emb[:, j:j+K, :]
            grad_window = grad_h[:, j, :]
            grad_W_conv += np.einsum('bke,bf->kef', window, grad_window)
            grad_b_conv += grad_window.sum(axis=0)
            grad_pad_emb[:, j:j+K, :] += np.einsum('bf,kef->bke', grad_window, W_conv)
        grad_emb = grad_pad_emb[:, 1:-1, :]

        grad_W_emb = np.zeros_like(W_emb)
        grad_W_pos = np.zeros_like(W_pos)
        np.add.at(grad_W_emb, X_batch, grad_emb)
        grad_W_pos += grad_emb.sum(axis=0)

        grads = [grad_W_emb, grad_W_pos, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
        for p, g in zip(params, grads):
            g += L2 * p
        return loss, grads

    indices = np.arange(n)
    for epoch in range(MAX_EPOCHS):
        rng.shuffle(indices)
        total_loss = 0.0
        for s in range(0, n, BATCH):
            idx = indices[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            loss, grads = loss_and_grad(X_batch, y_batch)
            total_loss += loss * len(idx)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E3144
    out = struct.pack("<6i", magic, d, E, K, F, C)
    out += W_emb.astype("<f4").tobytes()
    out += W_pos.astype("<f4").tobytes()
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
#include <float.h>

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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E3144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected_floats = (long)256 * E + (long)d * E + (long)K * E * F + F + (long)F * C + C;
    long expected_bytes = 24 + 4 * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected_bytes); return 3; }

    float *ptr = (float *)(wb + 24);
    float *byte_emb = ptr; ptr += 256 * E;
    float *pos_emb = ptr; ptr += d * E;
    float *W_conv = ptr; ptr += K * E * F;
    float *b_conv = ptr; ptr += F;
    float *W_lin = ptr; ptr += F * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = (float *)malloc((size_t)d * E * sizeof(float));
    float *pooled = (float *)malloc((size_t)F * sizeof(float));
    float *scores = (float *)malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            const float *be = byte_emb + (size_t)byte * E;
            const float *pe = pos_emb + (size_t)j * E;
            float *e = emb + (size_t)j * E;
            for (int e_idx = 0; e_idx < E; e_idx++) {
                e[e_idx] = be[e_idx] + pe[e_idx];
            }
        }

        for (int f = 0; f < F; f++) {
            float max_val = -FLT_MAX;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_idx = j + kk - 1;
                    if (pos_idx >= 0 && pos_idx < d) {
                        const float *e = emb + (size_t)pos_idx * E;
                        const float *w = W_conv + ((size_t)kk * E) * F + f;
                        for (int e_idx = 0; e_idx < E; e_idx++) {
                            sum += e[e_idx] * w[e_idx * F];
                        }
                    }
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[(size_t)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb);
    free(pooled);
    free(scores);
    free(wb);
    if (x) free(x);
    return 0;
}
```