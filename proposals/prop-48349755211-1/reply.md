```hypothesis
Family: label-attn1 (single-head attention over 16-byte context with shared token embeddings).
Why: Character-level language modeling benefits from modeling long-range dependencies beyond fixed n-grams; a tiny attention layer can weigh relevant context positions dynamically while staying extremely compact (≈50 KiB weights). The model shares token embeddings across positions and adds learned positional embeddings, then attends with a single learned query vector.
Failure signal: If dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-attn1: single-head attention over 16-byte context.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x4154544E, D=32, C=65, L=16,
  E[256*D], P[16*D], Wk[D*D], Wv[D*D], q[D], Wo[D*C], bo[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
D = 32
BATCH = 64
EPOCHS_TUNE = 5
EPOCHS_FULL = 10
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2 = 1e-5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng):
    E = (rng.normal(0, 0.02, (256, D))).astype(np.float32)
    P = (rng.normal(0, 0.02, (16, D))).astype(np.float32)
    Wk = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    Wv = (rng.normal(0, 0.02, (D, D))).astype(np.float32)
    q = (rng.normal(0, 0.02, (D,))).astype(np.float32)
    Wo = (rng.normal(0, 0.02, (D, 65))).astype(np.float32)
    bo = np.zeros(65, np.float32)
    return [E, P, Wk, Wv, q, Wo, bo]


def forward(X, params):
    E, P, Wk, Wv, q, Wo, bo = params
    # X: (N, 16) uint8
    N = X.shape[0]
    # Embed: (N, 16, D)
    emb = E[X] + P[None, :, :]          # broadcasting
    # Keys, Values: (N, 16, D)
    K = emb @ Wk
    V = emb @ Wv
    # Query: (D,) -> scores (N, 16)
    scores = (K @ q) / math.sqrt(D)      # (N, 16)
    # Softmax over positions
    scores -= scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    attn = exp_scores / exp_scores.sum(axis=1, keepdims=True)   # (N, 16)
    # Context: (N, D)
    ctx = (attn[:, :, None] * V).sum(axis=1)
    # Logits: (N, C)
    logits = ctx @ Wo + bo
    return logits, attn, K, V, ctx, emb


def loss_and_grad(X, y, params):
    E, P, Wk, Wv, q, Wo, bo = params
    N = X.shape[0]
    logits, attn, K, V, ctx, emb = forward(X, params)
    # Cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    ce = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # L2 regularization
    l2 = L2 * sum((p * p).sum() for p in params)
    loss = ce + l2
    # Backprop
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # Output layer
    dWo = ctx.T @ dlogits + 2 * L2 * Wo
    dbo = dlogits.sum(axis=0) + 2 * L2 * bo
    dctx = dlogits @ Wo.T
    # Attention weighted sum
    dV = attn[:, :, None] * dctx[:, None, :]          # (N,16,D)
    dattn = (dctx[:, None, :] * V).sum(axis=2)        # (N,16)
    # Softmax backprop
    dscores = attn * (dattn - (attn * dattn).sum(axis=1, keepdims=True))
    # Scores = (K @ q) / sqrt(D)
    dq = (K * dscores[:, :, None]).sum(axis=(0,1)) / math.sqrt(D) + 2 * L2 * q
    dK = (dscores[:, :, None] * q[None, None, :]) / math.sqrt(D)
    # K = emb @ Wk, V = emb @ Wv
    dWk = np.einsum('nij,nik->jk', emb, dK) + 2 * L2 * Wk
    dWv = np.einsum('nij,nik->jk', emb, dV) + 2 * L2 * Wv
    demb = dK @ Wk.T + dV @ Wv.T
    # emb = E[X] + P
    dE = np.zeros_like(E)
    np.add.at(dE, X.ravel(), demb.reshape(-1, D))
    dP = demb.sum(axis=0) + 2 * L2 * P
    return loss, [dE, dP, dWk, dWv, dq, dWo, dbo]


def train_loop(X, y, params, lr, epochs, rng):
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    N = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            loss, grads = loss_and_grad(X[idx], y[idx], params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def accuracy(X, y, params):
    logits, *_ = forward(X, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def pack_weights(params):
    E, P, Wk, Wv, q, Wo, bo = params
    magic = 0x4154544E  # "ATTN"
    hdr = struct.pack("<4i", magic, D, 65, 16)
    body = (E.astype("<f4").tobytes() +
            P.astype("<f4").tobytes() +
            Wk.astype("<f4").tobytes() +
            Wv.astype("<f4").tobytes() +
            q.astype("<f4").tobytes() +
            Wo.astype("<f4").tobytes() +
            bo.astype("<f4").tobytes())
    return hdr + body


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    tune_sz = n // 5
    X_tr, y_tr = X[:-tune_sz], y[:-tune_sz]
    X_tu, y_tu = X[-tune_sz:], y[-tune_sz:]

    rng = np.random.default_rng(SEED)
    best_lr, best_acc = None, -1.0
    for lr in LR_CANDIDATES:
        params = init_params(rng)
        train_loop(X_tr, y_tr, params, lr, EPOCHS_TUNE, rng)
        acc = accuracy(X_tu, y_tu, params)
        if acc > best_acc:
            best_acc, best_lr = acc, lr

    # Retrain on all data
    params = init_params(rng)
    train_loop(X, y, params, best_lr, EPOCHS_FULL, rng)
    open(sys.argv[4], "wb").write(pack_weights(params))


if __name__ == "__main__":
    main()
```

```c
/* label-attn1 inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte (class index 0..64). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4154544E) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], C = hd[2], L = hd[3];
    if (D != 32 || C != 65 || L != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4L * (256L*D + 16L*D + 2L*D*D + D + D*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *E = p; p += 256 * D;
    const float *P = p; p += 16 * D;
    const float *Wk = p; p += D * D;
    const float *Wv = p; p += D * D;
    const float *q = p; p += D;
    const float *Wo = p; p += D * C;
    const float *bo = p;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(16 * D * sizeof(float));
    float *K = malloc(16 * D * sizeof(float));
    float *V = malloc(16 * D * sizeof(float));
    float *scores = malloc(16 * sizeof(float));
    float *ctx = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // emb = E[xi] + P
        for (int t = 0; t < 16; t++) {
            const float *e = E + xi[t] * D;
            const float *pe = P + t * D;
            float *out = emb + t * D;
            for (int d = 0; d < D; d++) out[d] = e[d] + pe[d];
        }
        // K = emb @ Wk, V = emb @ Wv
        for (int t = 0; t < 16; t++) {
            const float *in = emb + t * D;
            float *kout = K + t * D;
            float *vout = V + t * D;
            for (int d = 0; d < D; d++) {
                float sumk = 0, sumv = 0;
                for (int kd = 0; kd < D; kd++) {
                    sumk += in[kd] * Wk[kd * D + d];
                    sumv += in[kd] * Wv[kd * D + d];
                }
                kout[d] = sumk; vout[d] = sumv;
            }
        }
        // scores = (K @ q) / sqrt(D)
        for (int t = 0; t < 16; t++) {
            float sum = 0;
            const float *kt = K + t * D;
            for (int d = 0; d < D; d++) sum += kt[d] * q[d];
            scores[t] = sum / sqrtf((float)D);
        }
        // softmax
        float maxs = scores[0];
        for (int t = 1; t < 16; t++) if (scores[t] > maxs) maxs = scores[t];
        float sumexp = 0;
        for (int t = 0; t < 16; t++) {
            scores[t] = expf(scores[t] - maxs);
            sumexp += scores[t];
        }
        for (int t = 0; t < 16; t++) scores[t] /= sumexp;

        // ctx = sum_t scores[t] * V[t]
        for (int d = 0; d < D; d++) ctx[d] = 0;
        for (int t = 0; t < 16; t++) {
            float w = scores[t];
            const float *vt = V + t * D;
            for (int d = 0; d < D; d++) ctx[d] += w * vt[d];
        }

        // logits = ctx @ Wo + bo
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int d = 0; d < D; d++) sum += ctx[d] * Wo[d * C + c];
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