```hypothesis
Family: label-rnn — a small Elman RNN with 64-dim embeddings and 128 hidden units, trained with Adam+L2.
Why: Character-level language modeling benefits from sequential processing; RNNs capture long-range dependencies better than fixed-context n-grams or shallow MLPs.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn), the 24k training samples are insufficient for neural sequence models to beat a well-tuned Kneser-Ney baseline.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
EMBED_DIM = 64
HIDDEN_SIZE = 128

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    E = (rng.normal(0, 1/math.sqrt(EMBED_DIM), (256, EMBED_DIM))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(2.0/EMBED_DIM), (EMBED_DIM, HIDDEN_SIZE))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0/HIDDEN_SIZE), (HIDDEN_SIZE, HIDDEN_SIZE))).astype(np.float32)
    b_h = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0/HIDDEN_SIZE), (HIDDEN_SIZE, C))).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            emb = E[x_batch]  # (B, 16, EMBED_DIM)
            h = np.zeros((B, HIDDEN_SIZE), dtype=np.float32)
            h_seq = np.zeros((B, d, HIDDEN_SIZE), dtype=np.float32)
            for step in range(d):
                x_t = emb[:, step, :]
                h = np.tanh(x_t @ W_xh + h @ W_hh + b_h)
                h_seq[:, step, :] = h
            logits = h @ W_hy + b_y

            # Loss gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Backward
            dE = np.zeros_like(E)
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dW_hy = np.zeros_like(W_hy)
            db_y = np.zeros_like(b_y)

            dW_hy = h_seq[:, -1, :].T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh_next = dlogits @ W_hy.T

            for step in reversed(range(d)):
                h_t = h_seq[:, step, :]
                dh = dh_next
                dtanh = (1.0 - h_t * h_t) * dh
                x_t = emb[:, step, :]
                dW_xh += x_t.T @ dtanh
                h_prev = h_seq[:, step-1, :] if step > 0 else np.zeros((B, HIDDEN_SIZE))
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)
                dh_next = dtanh @ W_hh.T
                dx_t = dtanh @ W_xh.T
                for b in range(B):
                    dE[x_batch[b, step]] += dx_t[b]

            # L2
            dE += L2 * E
            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh
            dW_hy += L2 * W_hy

            # Adam update
            grads = [dE, dW_xh, dW_hh, db_h, dW_hy, db_y]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", 0x524E4E31, d, EMBED_DIM, HIDDEN_SIZE, C)
    out += E.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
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

static void gemv(const float *x, const float *A, const float *b, float *y, int m, int n) {
    for (int j = 0; j < n; j++) {
        float sum = b ? b[j] : 0.0f;
        for (int i = 0; i < m; i++) {
            sum += x[i] * A[i * n + j];
        }
        y[j] = sum;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int embed_dim = hd[2];
    int hidden = hd[3];
    int C = hd[4];

    long expected = 20
        + 256L * embed_dim
        + (long)embed_dim * hidden
        + (long)hidden * hidden
        + hidden
        + (long)hidden * C
        + C;
    expected *= sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * embed_dim;
    const float *W_xh = p; p += embed_dim * hidden;
    const float *W_hh = p; p += hidden * hidden;
    const float *b_h = p; p += hidden;
    const float *W_hy = p; p += hidden * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(embed_dim * sizeof(float));
    float *h = malloc(hidden * sizeof(float));
    float *h_new = malloc(hidden * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(hidden * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, hidden * sizeof(float));

        for (int step = 0; step < d; step++) {
            const float *e = E + xi[step] * embed_dim;
            memcpy(emb, e, embed_dim * sizeof(float));

            gemv(emb, W_xh, NULL, tmp, embed_dim, hidden);

            for (int j = 0; j < hidden; j++) {
                float sum = 0.0f;
                for (int k = 0; k < hidden; k++) {
                    sum += h[k] * W_hh[k * hidden + j];
                }
                tmp[j] += sum;
            }

            for (int j = 0; j < hidden; j++) {
                tmp[j] += b_h[j];
                h_new[j] = tanhf(tmp[j]);
            }

            float *swap = h; h = h_new; h_new = swap;
        }

        gemv(h, W_hy, b_y, logits, hidden, C);

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb); free(h); free(h_new); free(logits); free(tmp);
    free(wb);
    if (x) free(x);
    return 0;
}
```