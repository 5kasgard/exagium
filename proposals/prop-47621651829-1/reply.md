```hypothesis
The label-attn1 family uses a single-head self-attention mechanism over the 16-byte context with shared token and positional embeddings. This allows dynamic weighting of context positions, capturing long-range dependencies better than fixed n-grams while generalizing via low-dimensional embeddings. If dev accuracy does not exceed 0.5157 (label-kn), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters
D = 32          # embedding / attention dimension
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 200
PATIENCE = 10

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

def cross_entropy(logits, y):
    p = softmax(logits)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

def forward(X, params, cache=False):
    E, P, Wq, Wk, Wv, Wout, bout = params
    N, L = X.shape
    # embeddings: (N, L, D)
    emb = E[X] + P
    # Q, K, V: (N, L, D)
    Q = emb @ Wq
    K = emb @ Wk
    V = emb @ Wv
    # attention scores: (N, L, L)
    scores = (Q @ K.transpose(0, 2, 1)) / math.sqrt(D)
    attn = softmax(scores)
    # context: (N, L, D)
    ctx = attn @ V
    # take last position
    last = ctx[:, -1, :]
    logits = last @ Wout + bout
    if cache:
        return logits, (emb, Q, K, V, scores, attn, ctx, last)
    return logits

def backward(X, y, params, cache):
    E, P, Wq, Wk, Wv, Wout, bout = params
    emb, Q, K, V, scores, attn, ctx, last = cache
    N, L = X.shape
    # dlogits: (N, C)
    p = softmax(Q @ K.transpose(0, 2, 1) / math.sqrt(D) @ V @ Wout + bout)  # recompute logits
    p[np.arange(N), y] -= 1
    p /= N
    # dWout, dbout
    dWout = last.T @ p
    dbout = p.sum(0)
    # dlast: (N, D)
    dlast = p @ Wout.T
    # dctx: (N, L, D) - only last position gets gradient
    dctx = np.zeros_like(ctx)
    dctx[:, -1, :] = dlast
    # dattn, dV
    dV = attn.transpose(0, 2, 1) @ dctx
    dattn = dctx @ V.transpose(0, 2, 1)
    # dscores from dattn (softmax backward)
    dscores = attn * (dattn - (attn * dattn).sum(axis=-1, keepdims=True))
    # dQ, dK
    dQ = dscores @ K / math.sqrt(D)
    dK = dscores.transpose(0, 2, 1) @ Q / math.sqrt(D)
    # demb from Q, K, V
    demb = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    # dE, dP
    dE = np.zeros_like(E)
    dP = np.zeros_like(P)
    np.add.at(dE, X, demb)
    dP += demb.sum(0)
    # dWq, dWk, dWv
    dWq = emb.transpose(0, 2, 1) @ dQ
    dWq = dWq.sum(0)
    dWk = emb.transpose(0, 2, 1) @ dK
    dWk = dWk.sum(0)
    dWv = emb.transpose(0, 2, 1) @ dV
    dWv = dWv.sum(0)
    # add L2
    dWout += L2 * Wout
    dWq += L2 * Wq
    dWk += L2 * Wk
    dWv += L2 * Wv
    dE += L2 * E
    dP += L2 * P
    return (dE, dP, dWq, dWk, dWv, dWout, dbout)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    L = X.shape[1]
    rng = np.random.default_rng(SEED)

    # split: last 20% for validation
    n = len(X)
    n_val = n // 5
    idx = np.arange(n)
    tr_idx, val_idx = idx[:-n_val], idx[-n_val:]
    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xval, yval = X[val_idx], y[val_idx]

    # init params
    scale = 0.02
    E = rng.normal(0, scale, (256, D)).astype(np.float32)
    P = rng.normal(0, scale, (L, D)).astype(np.float32)
    Wq = rng.normal(0, scale, (D, D)).astype(np.float32)
    Wk = rng.normal(0, scale, (D, D)).astype(np.float32)
    Wv = rng.normal(0, scale, (D, D)).astype(np.float32)
    Wout = rng.normal(0, scale, (D, C)).astype(np.float32)
    bout = np.zeros(C, np.float32)
    params = [E, P, Wq, Wk, Wv, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val = float('inf')
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), BATCH):
            batch_idx = order[s:s+BATCH]
            xb, yb = Xtr[batch_idx], ytr[batch_idx]
            logits, cache = forward(xb, params, cache=True)
            grads = backward(xb, yb, params, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                mhat = m[i] / (1 - beta1 ** t)
                vhat = v[i] / (1 - beta2 ** t)
                p -= LR * mhat / (np.sqrt(vhat) + eps)
        # validation
        val_logits = forward(Xval, params)
        val_loss = cross_entropy(val_logits, yval)
        if val_loss < best_val:
            best_val = val_loss
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    # retrain on all data for the best epoch count? We'll just use best_params and do a few epochs on all data.
    # For simplicity, we'll use the best_params and fine-tune on full data for a few epochs.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(10):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            xb, yb = X[batch_idx], y[batch_idx]
            logits, cache = forward(xb, params, cache=True)
            grads = backward(xb, yb, params, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                mhat = m[i] / (1 - beta1 ** t)
                vhat = v[i] / (1 - beta2 ** t)
                p -= LR * mhat / (np.sqrt(vhat) + eps)

    E, P, Wq, Wk, Wv, Wout, bout = params
    # write weights.bin
    # magic: 0x4154544E ('ATTN'), d, L, D, C
    out = struct.pack("<5i", 0x4154544E, X.shape[1], L, D, C)
    out += E.astype("<f4").tobytes()
    out += P.astype("<f4").tobytes()
    out += Wq.astype("<f4").tobytes()
    out += Wk.astype("<f4").tobytes()
    out += Wv.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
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

#define MAX_D 16
#define MAX_DIM 32
#define MAX_C 65

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], L = hd[2], D = hd[3], C = hd[4];
    if (d != 16 || L != 16 || D > MAX_DIM || C > MAX_C || C < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20
        + 256L * D * 4
        + L * D * 4
        + 3L * D * D * 4
        + D * C * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *E = ptr; ptr += 256 * D;
    const float *P = ptr; ptr += L * D;
    const float *Wq = ptr; ptr += D * D;
    const float *Wk = ptr; ptr += D * D;
    const float *Wv = ptr; ptr += D * D;
    const float *Wout = ptr; ptr += D * C;
    const float *bout = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float emb[MAX_D][MAX_DIM];
    float Q[MAX_D][MAX_DIM];
    float K[MAX_D][MAX_DIM];
    float V[MAX_D][MAX_DIM];
    float scores[MAX_D][MAX_D];
    float attn[MAX_D][MAX_D];
    float ctx[MAX_D][MAX_DIM];
    float last[MAX_DIM];
    float logits[MAX_C];
    float tmp[MAX_DIM];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embeddings + positional
        for (int t = 0; t < L; t++) {
            int byte = xi[t];
            const float *e = E + byte * D;
            const float *p = P + t * D;
            for (int j = 0; j < D; j++) emb[t][j] = e[j] + p[j];
        }

        // Q, K, V
        for (int t = 0; t < L; t++) {
            for (int j = 0; j < D; j++) {
                float sum_q = 0, sum_k = 0, sum_v = 0;
                for (int k2 = 0; k2 < D; k2++) {
                    float w = emb[t][k2];
                    sum_q += w * Wq[k2 * D + j];
                    sum_k += w * Wk[k2 * D + j];
                    sum_v += w * Wv[k2 * D + j];
                }
                Q[t][j] = sum_q;
                K[t][j] = sum_k;
                V[t][j] = sum_v;
            }
        }

        // scores = Q K^T / sqrt(D)
        float scale = 1.0f / sqrtf(D);
        for (int t1 = 0; t1 < L; t1++) {
            for (int t2 = 0; t2 < L; t2++) {
                float sum = 0;
                for (int j = 0; j < D; j++) sum += Q[t1][j] * K[t2][j];
                scores[t1][t2] = sum * scale;
            }
        }

        // softmax per row
        for (int t1 = 0; t1 < L; t1++) {
            float maxv = scores[t1][0];
            for (int t2 = 1; t2 < L; t2++) if (scores[t1][t2] > maxv) maxv = scores[t1][t2];
            float sum = 0;
            for (int t2 = 0; t2 < L; t2++) {
                float v = expf(scores[t1][t2] - maxv);
                attn[t1][t2] = v;
                sum += v;
            }
            for (int t2 = 0; t2 < L; t2++) attn[t1][t2] /= sum;
        }

        // ctx = attn V
        for (int t1 = 0; t1 < L; t1++) {
            for (int j = 0; j < D; j++) {
                float sum = 0;
                for (int t2 = 0; t2 < L; t2++) sum += attn[t1][t2] * V[t2][j];
                ctx[t1][j] = sum;
            }
        }

        // last position
        for (int j = 0; j < D; j++) last[j] = ctx[L-1][j];

        // logits = last Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < D; j++) sum += last[j] * Wout[j * C + c];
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