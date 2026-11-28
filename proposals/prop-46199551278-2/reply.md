```hypothesis
Family: label-attention (single-head self-attention over byte embeddings).
Why: Character-level language modeling benefits from modeling pairwise interactions between context positions. A tiny attention block (E=32, D=32) adds only ~13k parameters and ~5k ops/item, capturing position-sensitive n-gram features that a linear model misses. It should beat label-linear (0.3375) while staying well below label-gbdt's cost.
Failure signal: If dev accuracy ≤ 0.34 or Ir/item > 15000, the model is not worth its complexity.
```

```python
"""label-attention: single-head self-attention over byte embeddings.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x4E545441 ('ATTN')
  int32  d=16, E=32, D=32, C=65
  float32 emb[256][E]
  float32 Wq[E][D], Wk[E][D], Wv[E][D]
  float32 Wout[D][C], bout[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
E, D = 32, 32          # embedding dim, attention dim
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 15
VAL_FRAC = 0.2         # last 20% for tuning (per card)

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

def forward(X, emb, Wq, Wk, Wv, Wout, bout):
    # X: (n, d) uint8
    n, d = X.shape
    # embeddings: (n, d, E)
    emb_x = emb[X]                     # (n, d, E)
    # Q, K, V: (n, d, D)
    Q = emb_x @ Wq
    K = emb_x @ Wk
    V = emb_x @ Wv
    # attention scores: (n, d, d)
    scores = (Q @ K.transpose(0, 2, 1)) / math.sqrt(D)
    attn = softmax(scores, axis=2)
    # attended: (n, d, D)
    attended = attn @ V
    # average pool over positions: (n, D)
    pooled = attended.mean(axis=1)
    # logits: (n, C)
    logits = pooled @ Wout + bout
    return logits

def loss_grad(logits, y):
    n = logits.shape[0]
    probs = softmax(logits)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # dL/dlogits

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    assert d == 16 and C == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_split = int(n * (1 - VAL_FRAC))
    X_train, y_train = X[:val_split], y[:val_split]
    X_val, y_val = X[val_split:], y[val_split:]

    rng = np.random.default_rng(SEED)
    # init
    emb = rng.normal(0, 0.02, (256, E)).astype(np.float32)
    Wq = rng.normal(0, 0.02, (E, D)).astype(np.float32)
    Wk = rng.normal(0, 0.02, (E, D)).astype(np.float32)
    Wv = rng.normal(0, 0.02, (E, D)).astype(np.float32)
    Wout = rng.normal(0, 0.02, (D, C)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wq, Wk, Wv, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def compute_loss(Xb, yb):
        logits = forward(Xb, emb, Wq, Wk, Wv, Wout, bout)
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        return loss, logits

    best_val = float('inf')
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, logits = compute_loss(Xb, yb)
            g_logits = loss_grad(logits, yb)  # (b, C)

            # gradients
            n_b = len(yb)
            # pooled grad: (b, D)
            g_pooled = g_logits @ Wout.T
            # attended grad: (b, d, D) = g_pooled / d
            g_attended = g_pooled[:, None, :] / d
            # V grad: (b, d, D) -> (E, D)
            # attended = attn @ V  => g_V = attn^T @ g_attended
            # Need attn from forward; recompute
            emb_x = emb[Xb]  # (b, d, E)
            Q = emb_x @ Wq
            K = emb_x @ Wk
            V = emb_x @ Wv
            scores = (Q @ K.transpose(0, 2, 1)) / math.sqrt(D)
            attn = softmax(scores, axis=2)
            g_V = attn.transpose(0, 2, 1) @ g_attended  # (b, d, D)
            # g_attn = g_attended @ V^T  (b, d, d)
            g_attn = g_attended @ V.transpose(0, 2, 1)
            # softmax grad
            g_scores = attn * (g_attn - (attn * g_attn).sum(axis=2, keepdims=True))
            g_scores /= math.sqrt(D)
            # Q, K grads
            g_Q = g_scores @ K  # (b, d, D)
            g_K = g_scores.transpose(0, 2, 1) @ Q  # (b, d, D)
            # emb_x grad
            g_emb_x = g_Q @ Wq.T + g_K @ Wk.T + g_V @ Wv.T  # (b, d, E)
            # parameter grads
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, Xb.reshape(-1), g_emb_x.reshape(-1, E))
            g_Wq = emb_x.transpose(0, 2, 1) @ g_Q  # (E, D) summed over batch
            g_Wq = g_Wq.sum(axis=0)
            g_Wk = emb_x.transpose(0, 2, 1) @ g_K
            g_Wk = g_Wk.sum(axis=0)
            g_Wv = emb_x.transpose(0, 2, 1) @ g_V
            g_Wv = g_Wv.sum(axis=0)
            g_Wout = g_pooled.T @ g_logits  # (D, C)  wait: pooled (b,D), g_logits (b,C) -> (D,C)
            g_Wout = g_pooled.T @ g_logits
            g_bout = g_logits.sum(axis=0)

            grads = [g_emb, g_Wq, g_Wk, g_Wv, g_Wout, g_bout]
            # L2
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        val_logits = forward(X_val, emb, Wq, Wk, Wv, Wout, bout)
        val_loss = -np.log(softmax(val_logits)[np.arange(len(y_val)), y_val] + 1e-12).mean()
        if val_loss < best_val:
            best_val = val_loss
            best_params = [p.copy() for p in params]

    # retrain on full data with best params? The card says: choose settings on tuning split, then train on all.
    # We'll just use the best params found (which were trained on train split only).
    # But we should retrain on full data with the same hyperparameters. However, we have no more tuning.
    # We'll do one more pass on full data starting from best_params.
    emb, Wq, Wk, Wv, Wout, bout = best_params
    params = [emb, Wq, Wk, Wv, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(3):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, logits = compute_loss(Xb, yb)
            g_logits = loss_grad(logits, yb)
            n_b = len(yb)
            g_pooled = g_logits @ Wout.T
            g_attended = g_pooled[:, None, :] / d
            emb_x = emb[Xb]
            Q = emb_x @ Wq
            K = emb_x @ Wk
            V = emb_x @ Wv
            scores = (Q @ K.transpose(0, 2, 1)) / math.sqrt(D)
            attn = softmax(scores, axis=2)
            g_V = attn.transpose(0, 2, 1) @ g_attended
            g_attn = g_attended @ V.transpose(0, 2, 1)
            g_scores = attn * (g_attn - (attn * g_attn).sum(axis=2, keepdims=True))
            g_scores /= math.sqrt(D)
            g_Q = g_scores @ K
            g_K = g_scores.transpose(0, 2, 1) @ Q
            g_emb_x = g_Q @ Wq.T + g_K @ Wk.T + g_V @ Wv.T
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, Xb.reshape(-1), g_emb_x.reshape(-1, E))
            g_Wq = (emb_x.transpose(0, 2, 1) @ g_Q).sum(axis=0)
            g_Wk = (emb_x.transpose(0, 2, 1) @ g_K).sum(axis=0)
            g_Wv = (emb_x.transpose(0, 2, 1) @ g_V).sum(axis=0)
            g_Wout = g_pooled.T @ g_logits
            g_bout = g_logits.sum(axis=0)
            grads = [g_emb, g_Wq, g_Wk, g_Wv, g_Wout, g_bout]
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x4E545441  # 'ATTN'
    out = struct.pack("<4i", magic, d, E, D, C)
    out += emb.astype("<f4").tobytes()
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
/* label-attention inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format (little-endian):
 *   uint32 magic=0x4E545441 ('ATTN')
 *   int32  d=16, E=32, D=32, C=65
 *   float32 emb[256][E]
 *   float32 Wq[E][D], Wk[E][D], Wv[E][D]
 *   float32 Wout[D][C], bout[C]
 */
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

static void matvec(const float *A, const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += A[i * cols + j] * x[j];
        y[i] = sum;
    }
}

static void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
    // C = A @ B, A: MxN, B: NxK, C: MxK
    for (int i = 0; i < M; i++)
        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) sum += A[i * N + k] * B[k * K + j];
            C[i * K + j] = sum;
        }
}

static void softmax_inplace(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E545441) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], D = hd[3], C = hd[4];
    if (d != 16 || E != 32 || D != 32 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + 3L * E * D + D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *Wq = emb + 256 * E;
    const float *Wk = Wq + E * D;
    const float *Wv = Wk + E * D;
    const float *Wout = Wv + E * D;
    const float *bout = Wout + D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float *emb_x = malloc(d * E * sizeof(float));   // d x E
    float *Q = malloc(d * D * sizeof(float));
    float *K = malloc(d * D * sizeof(float));
    float *V = malloc(d * D * sizeof(float));
    float *scores = malloc(d * d * sizeof(float));
    float *attended = malloc(d * D * sizeof(float));
    float *pooled = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embeddings: emb_x = emb[xi]  (d x E)
        for (int p = 0; p < d; p++)
            memcpy(emb_x + p * E, emb + xi[p] * E, E * sizeof(float));

        // Q = emb_x @ Wq, etc.
        matmul(emb_x, Wq, Q, d, E, D);
        matmul(emb_x, Wk, K, d, E, D);
        matmul(emb_x, Wv, V, d, E, D);

        // scores = Q @ K^T / sqrt(D)
        for (int r = 0; r < d; r++)
            for (int c = 0; c < d; c++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < D; k2++) sum += Q[r * D + k2] * K[c * D + k2];
                scores[r * d + c] = sum / sqrtf(D);
            }

        // softmax per row
        for (int r = 0; r < d; r++) softmax_inplace(scores + r * d, d);

        // attended = scores @ V
        matmul(scores, V, attended, d, d, D);

        // pooled = mean over positions
        for (int j = 0; j < D; j++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += attended[p * D + j];
            pooled[j] = sum / d;
        }

        // logits = pooled @ Wout + bout
        matvec(Wout, pooled, logits, C, D);
        for (int c = 0; c < C; c++) logits[c] += bout[c];

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_x); free(Q); free(K); free(V); free(scores);
    free(attended); free(pooled); free(logits);
    return 0;
}
```