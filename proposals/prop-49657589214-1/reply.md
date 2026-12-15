```hypothesis
The CP-decomposition model (label-cp) factorizes the conditional probability tensor
P(y | x1..x16) as a sum of R rank-1 terms: logits_c = b_c + Σ_r V_cr ∏_j exp(U_j[x_j, r]).
This captures multiplicative interactions between context positions that n-gram models
miss, while staying tiny (R=16 → ~17k parameters) and deterministic. It should beat
label-kn (0.5157) by generalizing better to rare n-grams. Failure would show as
dev accuracy ≤0.40 (underfitting) or a large train-dev gap (overfitting).
```

```python
"""label-cp: CP-decomposition model for fixed-size byte contexts.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x43503131, int32 d, R, C; float32 logU[d][256][R], V[C][R], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS = 1e-2, 0.9, 0.999, 1e-8
BATCH = 64
EPOCHS_TUNE = 8
EPOCHS_FULL = 30
R_CANDIDATES = (8, 16, 32, 64)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, C, R, rng):
    # logU: (d, 256, R) ~ N(0, 0.01) so U ≈ 1
    logU = (rng.normal(0, 0.01, (d, 256, R))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, R))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    return logU, V, bias


def forward(logU, V, bias, X):
    # X: (N, d) uint8
    N, d = X.shape
    R = logU.shape[2]
    # gather logU for each position: (N, d, R)
    gathered = np.stack([logU[j, X[:, j], :] for j in range(d)], axis=1)
    # sum over positions -> (N, R)
    log_prod = gathered.sum(axis=1)
    # exp -> (N, R)
    prod = np.exp(log_prod)
    # logits = prod @ V.T + bias -> (N, C)
    logits = prod @ V.T + bias
    return logits, prod


def loss_and_grad(logU, V, bias, X, y):
    N = X.shape[0]
    logits, prod = forward(logU, V, bias, X)
    # stable softmax
    max_logit = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logit)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # cross-entropy loss
    ce = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # gradient of loss w.r.t logits: (probs - one_hot) / N
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # grad for bias: sum over batch
    dbias = dlogits.sum(axis=0)
    # grad for V: dlogits.T @ prod  (C, R)
    dV = dlogits.T @ prod
    # grad for prod: dlogits @ V  (N, R)
    dprod = dlogits @ V
    # grad for log_prod: dprod * prod  (since prod = exp(log_prod))
    dlog_prod = dprod * prod
    # grad for gathered: broadcast dlog_prod to (N, d, R)
    dgathered = dlog_prod[:, None, :]  # (N, 1, R)
    # grad for logU: scatter-add
    dlogU = np.zeros_like(logU)
    d, _, R = logU.shape
    for j in range(d):
        idx = X[:, j]
        np.add.at(dlogU[j], idx, dgathered[:, 0, :])
    return ce, dlogU, dV, dbias


def adam_step(param, grad, m, v, t, lr=LR):
    m[:] = BETA1 * m + (1 - BETA1) * grad
    v[:] = BETA2 * v + (1 - BETA2) * grad * grad
    m_hat = m / (1 - BETA1 ** t)
    v_hat = v / (1 - BETA2 ** t)
    param -= lr * m_hat / (np.sqrt(v_hat) + EPS)


def train_epoch(logU, V, bias, X, y, rng, state, t):
    N = X.shape[0]
    order = rng.permutation(N)
    total_loss = 0.0
    nb = 0
    for s in range(0, N, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        ce, dlogU, dV, dbias = loss_and_grad(logU, V, bias, xb, yb)
        total_loss += ce * len(yb)
        nb += len(yb)
        t += 1
        adam_step(logU, dlogU, state[0][0], state[0][1], t)
        adam_step(V, dV, state[1][0], state[1][1], t)
        adam_step(bias, dbias, state[2][0], state[2][1], t)
    return total_loss / nb, t


def accuracy(logU, V, bias, X, y):
    logits, _ = forward(logU, V, bias, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_R, best_acc = 0, -1.0
    for R in R_CANDIDATES:
        logU, V, bias = init_params(d, C, R, rng)
        state = [
            (np.zeros_like(logU), np.zeros_like(logU)),
            (np.zeros_like(V), np.zeros_like(V)),
            (np.zeros_like(bias), np.zeros_like(bias)),
        ]
        t = 0
        for _ in range(EPOCHS_TUNE):
            _, t = train_epoch(logU, V, bias, X_tr, y_tr, rng, state, t)
        acc = accuracy(logU, V, bias, X_val, y_val)
        if acc > best_acc:
            best_acc, best_R = acc, R
            print(f"R={R} val_acc={acc:.4f} -> best", file=sys.stderr)
        else:
            print(f"R={R} val_acc={acc:.4f}", file=sys.stderr)

    # retrain on all data with best_R
    print(f"Selected R={best_R}, training on full data...", file=sys.stderr)
    logU, V, bias = init_params(d, C, best_R, rng)
    state = [
        (np.zeros_like(logU), np.zeros_like(logU)),
        (np.zeros_like(V), np.zeros_like(V)),
        (np.zeros_like(bias), np.zeros_like(bias)),
    ]
    t = 0
    for epoch in range(EPOCHS_FULL):
        loss, t = train_epoch(logU, V, bias, X_all, y_all, rng, state, t)
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch+1} loss={loss:.4f}", file=sys.stderr)

    # write weights
    magic = 0x43503131
    out = struct.pack("<4i", magic, d, best_R, C)
    out += logU.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..C-1).
 * Weights: magic 0x43503131, int32 d, R, C; float32 logU[d][256][R], V[C][R], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x43503131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d != 16 || C != 65 || R <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16
        + (size_t)d * 256 * R * 4
        + (size_t)C * R * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *logU = (const float *)(hd + 4);
    const float *V = logU + (size_t)d * 256 * R;
    const float *bias = V + (size_t)C * R;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *prod = malloc(sizeof(float) * R);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int r = 0; r < R; r++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                size_t idx = ((size_t)j * 256 + xi[j]) * R + r;
                sum += logU[idx];
            }
            prod[r] = expf(sum);
        }

        for (int c = 0; c < C; c++) {
            float val = bias[c];
            for (int r = 0; r < R; r++)
                val += prod[r] * V[(size_t)c * R + r];
            logits[c] = val;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```