```hypothesis
Family: label-attn (single-head attention over byte embeddings). Why: Attention can model variable-length dependencies in the 16-byte context, capturing patterns like n-grams of varying lengths without fixed windows, potentially surpassing Kneser-Ney's fixed-order smoothing. The model is tiny (D=16, ~10k params) so inference is fast. Failure: If dev accuracy < 0.45, the hypothesis that attention outperforms n-gram smoothing here is falsified.
```

```python
"""label-attn: single-head attention over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 16                # embedding dimension
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 20
VOCAB = 256
CONTEXT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]          # 65
    ctx_len = card["input"]["bytes"]  # 16
    assert ctx_len == CONTEXT

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CONTEXT)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    E = (rng.standard_normal((VOCAB, D)) * math.sqrt(2.0 / VOCAB)).astype(np.float32)
    P = (rng.standard_normal((CONTEXT, D)) * math.sqrt(2.0 / CONTEXT)).astype(np.float32)
    V_emb = (rng.standard_normal((VOCAB, D)) * math.sqrt(2.0 / VOCAB)).astype(np.float32)
    q = (rng.standard_normal(D) * math.sqrt(2.0 / D)).astype(np.float32)
    W_out = (rng.standard_normal((C, D)) * math.sqrt(2.0 / C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [E, P, V_emb, q, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    sqrtD = math.sqrt(D)
    idx = np.arange(CONTEXT)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            xb = X[batch_idx]          # (B, 16)
            yb = y[batch_idx]          # (B,)
            B = xb.shape[0]

            # Forward
            emb = E[xb] + P            # (B, 16, D)
            val = V_emb[xb] + P        # (B, 16, D)
            scores = (emb @ q) / sqrtD # (B, 16)
            attn = softmax(scores, axis=1)  # (B, 16)
            c = (attn[:, :, None] * val).sum(axis=1)  # (B, D)
            logits = c @ W_out.T + b_out  # (B, C)

            # Loss gradient
            probs = softmax(logits, axis=1)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B  # (B, C)

            # Gradients
            dW_out = dlogits.T @ c + L2 * W_out
            db_out = dlogits.sum(axis=0) + L2 * b_out
            dc = dlogits @ W_out  # (B, D)

            # Backprop through attention
            dval = attn[:, :, None] * dc[:, None, :]  # (B, 16, D)
            dattn = (dc[:, None, :] * val).sum(axis=2)  # (B, 16)

            # dscores from dattn (softmax grad)
            dscores = attn * (dattn - (attn * dattn).sum(axis=1, keepdims=True))  # (B, 16)

            # demb and dq
            demb = dscores[:, :, None] * q[None, None, :] / sqrtD  # (B, 16, D)
            dq = (dscores[:, :, None] * emb).sum(axis=(0,1)) / sqrtD + L2 * q

            # Scatter gradients to E, P, V_emb
            dE = np.zeros_like(E)
            dP = np.zeros_like(P)
            dV_emb = np.zeros_like(V_emb)

            for i in range(CONTEXT):
                xi = xb[:, i]
                np.add.at(dE, xi, demb[:, i])
                np.add.at(dV_emb, xi, dval[:, i])
                dP[i] += demb[:, i].sum(axis=0) + dval[:, i].sum(axis=0)

            dE += L2 * E
            dP += L2 * P
            dV_emb += L2 * V_emb

            grads = [dE, dP, dV_emb, dq, dW_out, db_out]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    MAGIC = 0x4154544E  # 'ATTN'
    header = struct.pack("<5I", MAGIC, D, VOCAB, CONTEXT, C)
    blob = header
    for arr in [E, P, V_emb, q, W_out, b_out]:
        blob += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-attn inference: ./infer weights.bin in.rec N */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], VOCAB = hd[2], CONTEXT = hd[3], C = hd[4];
    if (D != 16 || VOCAB != 256 || CONTEXT != 16 || C != 65) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + VOCAB * D * 4      // E
        + CONTEXT * D * 4    // P
        + VOCAB * D * 4      // V_emb
        + D * 4              // q
        + C * D * 4          // W_out
        + C * 4;             // b_out
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *E = ptr; ptr += VOCAB * D;
    const float *P = ptr; ptr += CONTEXT * D;
    const float *V_emb = ptr; ptr += VOCAB * D;
    const float *q = ptr; ptr += D;
    const float *W_out = ptr; ptr += C * D;
    const float *b_out = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb[16][16], val[16][16], scores[16], attn[16], c[16], logits[65];
    const float sqrtD = 4.0f; // sqrt(16)

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // emb = E[xi] + P, val = V_emb[xi] + P
        for (int j = 0; j < 16; j++) {
            const float *e = E + xi[j] * D;
            const float *v = V_emb + xi[j] * D;
            const float *p = P + j * D;
            for (int d = 0; d < D; d++) {
                emb[j][d] = e[d] + p[d];
                val[j][d] = v[d] + p[d];
            }
        }

        // scores = emb @ q / sqrtD
        for (int j = 0; j < 16; j++) {
            float sum = 0.0f;
            for (int d = 0; d < D; d++) sum += emb[j][d] * q[d];
            scores[j] = sum / sqrtD;
        }

        // softmax scores -> attn
        float maxs = scores[0];
        for (int j = 1; j < 16; j++) if (scores[j] > maxs) maxs = scores[j];
        float sum_exp = 0.0f;
        for (int j = 0; j < 16; j++) { attn[j] = expf(scores[j] - maxs); sum_exp += attn[j]; }
        for (int j = 0; j < 16; j++) attn[j] /= sum_exp;

        // c = sum attn * val
        for (int d = 0; d < D; d++) {
            float sum = 0.0f;
            for (int j = 0; j < 16; j++) sum += attn[j] * val[j][d];
            c[d] = sum;
        }

        // logits = c @ W_out.T + b_out
        for (int cl = 0; cl < C; cl++) {
            float sum = b_out[cl];
            const float *w = W_out + cl * D;
            for (int d = 0; d < D; d++) sum += c[d] * w[d];
            logits[cl] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```