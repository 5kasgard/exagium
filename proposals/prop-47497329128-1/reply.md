```hypothesis
We propose "label-attn": a shared byte embedding with learned positional encodings, a single attention head over the 16 context positions, and a linear output layer. This captures sequential dependencies better than per-position independent models and can learn flexible n-gram-like weighting. If dev accuracy does not exceed 0.5157 (Kneser-Ney), it shows attention over 16 bytes is insufficient to beat explicit n-gram smoothing on this data scale.
```

```python
"""label-attn: shared embedding + positional encoding + attention head + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyperparameters
D = 32            # embedding dimension
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    probs = softmax(logits, axis=1)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    V = 256                             # byte vocabulary

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    # E: (V, D), P: (d, D), W: (D, D), v: (D,), b_attn: (D,), U: (C, D), b_out: (C,)
    scale = math.sqrt(6.0 / (V + D))
    E = rng.uniform(-scale, scale, (V, D)).astype(np.float32)
    P = rng.uniform(-scale, scale, (d, D)).astype(np.float32)
    W = rng.uniform(-scale, scale, (D, D)).astype(np.float32)
    v = rng.uniform(-scale, scale, D).astype(np.float32)
    b_attn = np.zeros(D, dtype=np.float32)
    U = rng.uniform(-scale, scale, (C, D)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [E, P, W, v, b_attn, U, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    t = 0

    # precompute one-hot targets for gradient? we'll compute on the fly
    steps_per_epoch = (N + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, (SAMPLES + BATCH - 1) // BATCH)

    for step in range(max_steps):
        # sample a minibatch (random permutation each epoch)
        if step % steps_per_epoch == 0:
            order = rng.permutation(N)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        if len(batch_idx) == 0:
            continue
        xb = X_bytes[batch_idx]          # (B, d)
        yb = y[batch_idx]                # (B,)

        B = xb.shape[0]

        # forward
        # embed: (B, d, D)
        x_emb = E[xb] + P[None, :, :]    # broadcast add positional

        # attention pre-activation: Z = x_emb @ W.T + b_attn  -> (B, d, D)
        Z = np.matmul(x_emb, W.T) + b_attn
        H = np.tanh(Z)                   # (B, d, D)

        # scores = H @ v -> (B, d)
        scores = np.matmul(H, v)

        # attention weights
        attn = softmax(scores, axis=1)   # (B, d)

        # context vector: weighted sum of x_emb
        context = np.sum(attn[:, :, None] * x_emb, axis=1)   # (B, D)

        # output logits
        logits = np.matmul(context, U.T) + b_out             # (B, C)

        # loss gradient
        dlogits = cross_entropy_grad(logits, yb)             # (B, C)

        # backward
        # dU, db_out
        dU = np.matmul(dlogits.T, context)                   # (C, D)
        db_out = np.sum(dlogits, axis=0)                     # (C,)

        # dcontext
        dcontext = np.matmul(dlogits, U)                     # (B, D)

        # dattn, dx_emb from context = sum_i attn_i * x_emb_i
        # dx_emb_i = attn_i[:,None] * dcontext
        dx_emb = attn[:, :, None] * dcontext[:, None, :]     # (B, d, D)
        # dattn_i = sum_j (dcontext_j * x_emb_i_j) = (dcontext * x_emb).sum(axis=2)
        dattn = np.sum(dcontext[:, None, :] * x_emb, axis=2) # (B, d)

        # dscores from softmax
        dscores = attn * (dattn - np.sum(attn * dattn, axis=1, keepdims=True))  # (B, d)

        # dH, dv from scores = H @ v
        dH = dscores[:, :, None] * v[None, None, :]          # (B, d, D)
        dv = np.sum(dscores[:, :, None] * H, axis=(0,1))     # (D,)

        # dZ from H = tanh(Z)
        dZ = dH * (1.0 - H * H)                              # (B, d, D)

        # dW, db_attn, dx_emb from Z = x_emb @ W.T + b_attn
        # dW = sum_{b,i} dZ[b,i,:,None] * x_emb[b,i,None,:]
        dW = np.matmul(dZ.transpose(0,2,1), x_emb).sum(axis=0)  # (D, D)
        db_attn = np.sum(dZ, axis=(0,1))                        # (D,)
        dx_emb += np.matmul(dZ, W)                              # (B, d, D)

        # dE, dP from x_emb = E[xb] + P
        # dE: scatter add dx_emb into E at indices xb
        dE = np.zeros_like(E)
        # vectorized scatter: for each position i, we add dx_emb[:,i,:] to E[xb[:,i]]
        for i in range(d):
            np.add.at(dE, xb[:, i], dx_emb[:, i, :])
        dP = np.sum(dx_emb, axis=0)  # (d, D)

        # L2 regularization gradients
        dE += L2 * E
        dP += L2 * P
        dW += L2 * W
        dv += L2 * v
        db_attn += L2 * b_attn
        dU += L2 * U
        db_out += L2 * b_out

        grads = [dE, dP, dW, dv, db_attn, dU, db_out]

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] *= 0.9; m[i] += 0.1 * gr
            v_adam[i] *= 0.999; v_adam[i] += 0.001 * gr * gr
            m_hat = m[i] / (1.0 - 0.9 ** t)
            v_hat = v_adam[i] / (1.0 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # format: magic (int32), d, D, C (int32), then float32 arrays in order:
    # E (V*D), P (d*D), W (D*D), v (D), b_attn (D), U (C*D), b_out (C)
    magic = 0x4C41544E  # "LATN"
    header = struct.pack("<4i", magic, d, D, C)
    arrays = [
        E.ravel(), P.ravel(), W.ravel(), v, b_attn, U.ravel(), b_out
    ]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-attn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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

static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4C41544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D != 32) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // expected file size: header(16) + float32 arrays
    long expected = 16
        + 4L * (256L * D)      // E
        + 4L * (d * D)         // P
        + 4L * (D * D)         // W
        + 4L * D               // v
        + 4L * D               // b_attn
        + 4L * (C * D)         // U
        + 4L * C;              // b_out
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *E = ptr; ptr += 256 * D;
    const float *P = ptr; ptr += d * D;
    const float *W = ptr; ptr += D * D;
    const float *v = ptr; ptr += D;
    const float *b_attn = ptr; ptr += D;
    const float *U = ptr; ptr += C * D;
    const float *b_out = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // temporary buffers
    float *x_emb = (float *)malloc(d * D * sizeof(float));
    float *Z = (float *)malloc(d * D * sizeof(float));
    float *H = (float *)malloc(d * D * sizeof(float));
    float *scores = (float *)malloc(d * sizeof(float));
    float *attn = (float *)malloc(d * sizeof(float));
    float *context = (float *)malloc(D * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // x_emb = E[xi] + P
        for (int p = 0; p < d; p++) {
            const float *e = E + xi[p] * D;
            const float *pe = P + p * D;
            float *xe = x_emb + p * D;
            for (int j = 0; j < D; j++) xe[j] = e[j] + pe[j];
        }

        // Z = x_emb @ W.T + b_attn
        for (int p = 0; p < d; p++) {
            const float *xe = x_emb + p * D;
            float *z = Z + p * D;
            for (int j = 0; j < D; j++) {
                float sum = b_attn[j];
                for (int k2 = 0; k2 < D; k2++) sum += xe[k2] * W[j * D + k2];
                z[j] = sum;
            }
        }

        // H = tanh(Z)
        for (int p = 0; p < d; p++) {
            float *h = H + p * D;
            const float *z = Z + p * D;
            for (int j = 0; j < D; j++) h[j] = tanh_f(z[j]);
        }

        // scores = H @ v
        for (int p = 0; p < d; p++) {
            const float *h = H + p * D;
            float sum = 0.0f;
            for (int j = 0; j < D; j++) sum += h[j] * v[j];
            scores[p] = sum;
        }

        // softmax
        float max_s = scores[0];
        for (int p = 1; p < d; p++) if (scores[p] > max_s) max_s = scores[p];
        float sum_exp = 0.0f;
        for (int p = 0; p < d; p++) {
            attn[p] = expf(scores[p] - max_s);
            sum_exp += attn[p];
        }
        for (int p = 0; p < d; p++) attn[p] /= sum_exp;

        // context = sum_p attn[p] * x_emb[p]
        for (int j = 0; j < D; j++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += attn[p] * x_emb[p * D + j];
            context[j] = sum;
        }

        // logits = U @ context + b_out
        for (int c = 0; c < C; c++) {
            const float *u = U + c * D;
            float sum = b_out[c];
            for (int j = 0; j < D; j++) sum += u[j] * context[j];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(Z); free(H); free(scores); free(attn); free(context); free(logits);
    if (x) free(x);
    return 0;
}
```