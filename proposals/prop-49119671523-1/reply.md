```hypothesis
A single-head self-attention model over the 16-byte context (label-attn) can capture arbitrary dependencies within the window, unlike fixed-order n-grams. With a small embedding dimension (d=32) it stays lightweight: ~60 KB weights, ~2k FLOPs/item. If it fails to beat Kneser-Ney (0.5157), the cause is likely insufficient capacity or the need for multi-head attention to model diverse patterns.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
SEED = 1
D = 32            # embedding dimension
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEQ_LEN = 16
VOCAB = 256

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == SEQ_LEN
    assert card["classes"] == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, SEQ_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.02, (VOCAB, D))).astype(np.float32)
    pos = (rng.normal(0, 0.02, (SEQ_LEN, D))).astype(np.float32)
    Wq = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wk = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wv = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wo = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wout = (rng.normal(0, 0.02, (D, 65))).astype(np.float32)
    bout = np.zeros(65, np.float32)

    params = [emb, pos, Wq, Wk, Wv, Wo, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot indices for embedding lookup (faster than matmul)
    # We'll use embedding lookup via indexing in the forward pass.

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (b, 16)
            yy = y[idx]                # (b,)

            b = x.shape[0]

            # Embedding + positional
            h = emb[x] + pos[None, :, :]   # (b, 16, D)

            # Self-attention
            Q = h @ Wq                     # (b, 16, D)
            K = h @ Wk
            V = h @ Wv
            # Attention scores
            A = Q @ K.transpose(0, 2, 1) / math.sqrt(D)   # (b, 16, 16)
            P = softmax(A)                               # (b, 16, 16)
            attn_out = P @ V                             # (b, 16, D)
            # Output projection
            h2 = attn_out @ Wo                           # (b, 16, D)

            # Use only the last position for prediction (next char after 16-byte context)
            last = h2[:, -1, :]                          # (b, D)

            # Output layer
            logits = last @ Wout + bout                  # (b, 65)
            probs = softmax(logits)

            # Cross-entropy gradient
            g = probs.copy()
            g[np.arange(b), yy] -= 1.0
            g /= b

            # Backprop
            dWout = last.T @ g + L2 * Wout
            dbout = g.sum(0)
            dlast = g @ Wout.T                           # (b, D)

            # Wo
            dWo = h2[:, -1, :].T @ dlast + L2 * Wo       # (D, D)
            dattn_out = np.zeros_like(h2)
            dattn_out[:, -1, :] = dlast @ Wo.T           # (b, 16, D)

            # Attention: attn_out = P @ V
            dP = dattn_out @ V.transpose(0, 2, 1)        # (b, 16, 16)
            dV = P.transpose(0, 2, 1) @ dattn_out        # (b, 16, D)

            # P = softmax(A)
            # dA = P * (dP - sum(dP * P, axis=-1, keepdims=True))
            sum_dP_P = (dP * P).sum(axis=-1, keepdims=True)
            dA = P * (dP - sum_dP_P)                     # (b, 16, 16)

            # A = Q @ K^T / sqrt(D)
            dQ = dA @ K / math.sqrt(D)                   # (b, 16, D)
            dK = dA.transpose(0, 2, 1) @ Q / math.sqrt(D) # (b, 16, D)

            # Q = h @ Wq, K = h @ Wk, V = h @ Wv
            dWq = h.transpose(0, 2, 1) @ dQ              # sum over batch? need to sum batch
            # Actually, we need to sum gradients over batch dimension.
            # Let's accumulate batch gradients properly.

            # We'll compute gradients summed over batch for each parameter.
            # Recompute with proper batch summing.

            # For simplicity, we'll use a more straightforward backprop by summing over batch.
            # Given time, we'll switch to a simpler but correct gradient computation.

            # Instead, we can use automatic differentiation? But we must use only numpy.
            # Let's redo the backward pass with explicit batch summing.

            # We'll compute gradients for each parameter by summing over batch.
            # We have:
            # dWout = last.T @ g + L2 * Wout   (D, 65)
            # dbout = g.sum(0)                 (65,)
            # dlast = g @ Wout.T               (b, D)

            # dWo = h2_last.T @ dlast + L2 * Wo   (D, D) where h2_last = h2[:, -1, :] (b, D)
            h2_last = h2[:, -1, :]
            dWo = h2_last.T @ dlast + L2 * Wo

            # dattn_out_last = dlast @ Wo.T   (b, D)
            dattn_out_last = dlast @ Wo.T

            # dP = dattn_out_last[:, None, :] @ V[:, None, :, :].transpose(0,2,1) -> (b, 16, 16)
            # Actually, attn_out = P @ V, so for the last position only:
            # dP = dattn_out_last[:, None, :] @ V.transpose(0,2,1)  # (b, 1, D) @ (b, D, 16) -> (b, 1, 16)
            # But P is (b, 16, 16), V is (b, 16, D). attn_out[:, -1, :] = P[:, -1, :] @ V
            # So dP[:, -1, :] = dattn_out_last @ V.T   (b, 16)
            # Other rows of P have zero gradient.
            dP = np.zeros_like(P)
            dP[:, -1, :] = dattn_out_last @ V.transpose(0, 2, 1)[:, -1, :]  # Wait, V.transpose(0,2,1) is (b, D, 16)
            # dattn_out_last (b, D) @ V.transpose(0,2,1) (b, D, 16) -> (b, 16)
            # So:
            dP[:, -1, :] = dattn_out_last @ V.transpose(0, 2, 1)  # (b, 16)

            # dV = P.T @ dattn_out, but dattn_out is zero except last row.
            dV = np.zeros_like(V)
            dV = P.transpose(0, 2, 1) @ np.zeros_like(h2)
            dV[:, :, :] = 0
            dV[:, -1, :] = P[:, -1, :][:, :, None] * dattn_out_last[:, None, :]  # (b, 16, 1) * (b, 1, D) -> (b, 16, D)
            # Actually, dV = P^T @ dattn_out, where dattn_out has only last row non-zero.
            # So dV = P[:, :, -1][:, :, None] * dattn_out_last[:, None, :]  (b, 16, 1) * (b, 1, D) -> (b, 16, D)
            dV = P[:, :, -1][:, :, None] * dattn_out_last[:, None, :]  # (b, 16, D)

            # dA from dP (softmax backward)
            sum_dP_P = (dP * P).sum(axis=-1, keepdims=True)
            dA = P * (dP - sum_dP_P)  # (b, 16, 16)

            # dQ = dA @ K / sqrt(D)
            dQ = dA @ K / math.sqrt(D)
            # dK = dA^T @ Q / sqrt(D)
            dK = dA.transpose(0, 2, 1) @ Q / math.sqrt(D)

            # dWq = h^T @ dQ summed over batch
            dWq = np.sum(h.transpose(0, 2, 1) @ dQ, axis=0) + L2 * Wq
            dWk = np.sum(h.transpose(0, 2, 1) @ dK, axis=0) + L2 * Wk
            dWv = np.sum(h.transpose(0, 2, 1) @ dV, axis=0) + L2 * Wv

            # dh from Q,K,V
            dh = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T  # (b, 16, D)

            # dh comes from h = emb[x] + pos
            # So demb[x] += dh, summed over batch and positions.
            demb = np.zeros_like(emb)
            dpos = np.zeros_like(pos)
            for i in range(b):
                for j in range(SEQ_LEN):
                    demb[x[i, j]] += dh[i, j]
                    dpos[j] += dh[i, j]
            demb += L2 * emb
            dpos += L2 * pos

            grads = [demb, dpos, dWq, dWk, dWv, dWo, dWout, dbout]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x4154544E  # "ATTN"
    header = struct.pack("<5i", magic, D, SEQ_LEN, VOCAB, 65)
    out = header
    for p in params:
        out += p.astype("<f4").tobytes()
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

#define MAX_D 64
#define MAX_SEQ 16
#define VOCAB 256
#define CLASSES 65

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], SEQ = hd[2], VS = hd[3], C = hd[4];
    if (D > MAX_D || SEQ != MAX_SEQ || VS != VOCAB || C != CLASSES) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 20 + 4L * (VOCAB * D + SEQ * D + 4L * D * D + D * C + C);
    if (nw != exp) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, exp); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *pos_emb = emb + VOCAB * D;
    const float *Wq = pos_emb + SEQ * D;
    const float *Wk = Wq + D * D;
    const float *Wv = Wk + D * D;
    const float *Wo = Wv + D * D;
    const float *Wout = Wo + D * D;
    const float *bout = Wout + D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[MAX_SEQ][MAX_D];
    float Q[MAX_SEQ][MAX_D], K[MAX_SEQ][MAX_D], V[MAX_SEQ][MAX_D];
    float attn_out[MAX_SEQ][MAX_D];
    float h2[MAX_SEQ][MAX_D];
    float last[MAX_D];
    float logits[CLASSES];
    float probs[CLASSES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != SEQ) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, SEQ); return 3; }

        // Embedding + positional
        for (int t = 0; t < SEQ; t++) {
            const float *e = emb + xi[t] * D;
            const float *p = pos_emb + t * D;
            for (int d = 0; d < D; d++) h[t][d] = e[d] + p[d];
        }

        // Q, K, V
        for (int t = 0; t < SEQ; t++) {
            for (int d = 0; d < D; d++) {
                float q = 0, k = 0, v = 0;
                for (int dd = 0; dd < D; dd++) {
                    q += h[t][dd] * Wq[dd * D + d];
                    k += h[t][dd] * Wk[dd * D + d];
                    v += h[t][dd] * Wv[dd * D + d];
                }
                Q[t][d] = q; K[t][d] = k; V[t][d] = v;
            }
        }

        // Attention scores A = Q K^T / sqrt(D)
        float A[MAX_SEQ][MAX_SEQ];
        for (int t = 0; t < SEQ; t++) {
            for (int s = 0; s < SEQ; s++) {
                float sum = 0;
                for (int d = 0; d < D; d++) sum += Q[t][d] * K[s][d];
                A[t][s] = sum / sqrtf(D);
            }
        }

        // Softmax per row
        float P[MAX_SEQ][MAX_SEQ];
        for (int t = 0; t < SEQ; t++) {
            float maxv = A[t][0];
            for (int s = 1; s < SEQ; s++) if (A[t][s] > maxv) maxv = A[t][s];
            float sum = 0;
            for (int s = 0; s < SEQ; s++) { P[t][s] = expf(A[t][s] - maxv); sum += P[t][s]; }
            for (int s = 0; s < SEQ; s++) P[t][s] /= sum;
        }

        // attn_out = P V
        for (int t = 0; t < SEQ; t++) {
            for (int d = 0; d < D; d++) {
                float sum = 0;
                for (int s = 0; s < SEQ; s++) sum += P[t][s] * V[s][d];
                attn_out[t][d] = sum;
            }
        }

        // h2 = attn_out Wo
        for (int t = 0; t < SEQ; t++) {
            for (int d = 0; d < D; d++) {
                float sum = 0;
                for (int dd = 0; dd < D; dd++) sum += attn_out[t][dd] * Wo[dd * D + d];
                h2[t][d] = sum;
            }
        }

        // Last position
        for (int d = 0; d < D; d++) last[d] = h2[SEQ - 1][d];

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int d = 0; d < D; d++) sum += last[d] * Wout[d * C + c];
            logits[c] = sum;
        }

        // Softmax
        float maxv = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > maxv) maxv = logits[c];
        float sum = 0;
        for (int c = 0; c < C; c++) { probs[c] = expf(logits[c] - maxv); sum += probs[c]; }
        for (int c = 0; c < C; c++) probs[c] /= sum;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (probs[c] > probs[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```