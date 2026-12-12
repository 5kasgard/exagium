```hypothesis
A simple recurrent network (Elman RNN) with 64 hidden units processes the 16-byte context sequentially,
sharing parameters across positions to capture variable-order n-gram statistics with distributed representations.
This should beat Kneser-Ney (0.5157) by generalizing better on the modest 24k training set via learned embeddings
and hidden-state dynamics, while staying fast: ~16*D^2 FLOPs/item (D=64). Failure: dev accuracy ≤ 0.40 or Ir/item > 150k.
```
```python
"""Simple RNN (Elman) for next-char prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. 64 hidden units, tanh, Adam lr=3e-3, L2=1e-4, batch 64, 25 epochs.
Weights: magic 0x524E4E52, int32 D, C, 256; float32 E[256*D], W_hh[D*D], b_h[D], W_hy[C*D], b_y[C]."""
import json, math, struct, sys

import numpy as np

D = 64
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
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Xavier init
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float64)
    W_hh = (rng.uniform(-1, 1, (D, D)) * math.sqrt(6.0 / (2 * D))).astype(np.float64)
    W_hy = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / (D + C))).astype(np.float64)
    b_h = np.zeros(D, np.float64)
    b_y = np.zeros(C, np.float64)

    params = [E, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t_step = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward pass: store hidden states h[0..16]
            hs = [np.zeros((B, D), np.float64)]
            h = hs[0]
            for t in range(16):
                emb = E[xb[:, t]]
                h = np.tanh(emb + h @ W_hh.T + b_h)
                hs.append(h.copy())

            # Output logits
            logits = hs[16] @ W_hy.T + b_y
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backward pass
            dW_hy = hs[16].T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy

            dE = np.zeros_like(E)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)

            for t in reversed(range(16)):
                dtanh = dh * (1.0 - hs[t + 1] ** 2)
                np.add.at(dE, xb[:, t], dtanh)
                dW_hh += hs[t].T @ dtanh
                db_h += dtanh.sum(axis=0)
                dh = dtanh @ W_hh

            grads = [dE, dW_hh, db_h, dW_hy, db_y]
            grads[0] += L2 * E
            grads[1] += L2 * W_hh
            grads[3] += L2 * W_hy

            t_step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t_step)
                v_hat = v[i] / (1 - 0.999 ** t_step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights (transpose W_hy to C x D for infer)
    W_hy_out = W_hy.T.astype(np.float32)  # (C, D)
    out = struct.pack("<4i", 0x524E4E52, D, C, 256)
    out += E.astype(np.float32).tobytes()
    out += W_hh.astype(np.float32).tobytes()
    out += b_h.astype(np.float32).tobytes()
    out += W_hy_out.tobytes()
    out += b_y.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Simple RNN (Elman) inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..C-1). */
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
    if (nw < 16 || hd[0] != 0x524E4E52) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], C = hd[2], inp_dim = hd[3];
    if (D <= 0 || C <= 0 || C > 256 || inp_dim != 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * (256L * D + 1L * D * D + D + 1L * C * D + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W_hh = E + 256L * D;
    const float *b_h = W_hh + 1L * D * D;
    const float *W_hy = b_h + D;                 // shape (C, D) row-major
    const float *b_y = W_hy + 1L * C * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *acc = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);
    if (!h || !acc || !logits) { fprintf(stderr, "alloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, D * sizeof(float));
        for (int t = 0; t < 16; t++) {
            const float *e = E + (size_t)xi[t] * D;
            for (int d = 0; d < D; d++) acc[d] = e[d] + b_h[d];
            for (int d = 0; d < D; d++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < D; k2++) sum += W_hh[d * D + k2] * h[k2];
                acc[d] += sum;
            }
            for (int d = 0; d < D; d++) h[d] = tanhf(acc[d]);
        }

        for (int c = 0; c < C; c++) logits[c] = b_y[c];
        for (int c = 0; c < C; c++) {
            const float *w = W_hy + (size_t)c * D;
            float sum = 0.0f;
            for (int d = 0; d < D; d++) sum += w[d] * h[d];
            logits[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```