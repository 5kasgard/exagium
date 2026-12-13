```hypothesis
Family: label-posattn (Positional Attention). Uses shared token embeddings (256×D), learned positional embeddings (16×D), a single attention head with a learned query vector to pool the 16 context positions into a D-dimensional context vector, then a linear output layer (65×D). This captures position-sensitive n-gram statistics more efficiently than per-position one-hot models (label-linear/label-mlp*) and should approach n-gram smoothing (label-kn) with far fewer parameters and lower inference cost. Failure: dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
GRID = [
    {"D": 32, "lr": 1e-3, "epochs_grid": 5, "epochs_full": 30, "batch": 64, "l2": 1e-4},
    {"D": 64, "lr": 1e-3, "epochs_grid": 5, "epochs_full": 30, "batch": 64, "l2": 1e-4},
    {"D": 64, "lr": 3e-3, "epochs_grid": 5, "epochs_full": 30, "batch": 64, "l2": 1e-4},
    {"D": 128, "lr": 1e-3, "epochs_grid": 5, "epochs_full": 30, "batch": 64, "l2": 1e-4},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_loss(logits, y):
    p = softmax(logits)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def init_params(D, C, rng):
    V = rng.normal(0, 0.02, (256, D)).astype(np.float32)
    P = rng.normal(0, 0.02, (16, D)).astype(np.float32)
    q = rng.normal(0, 0.02, D).astype(np.float32)
    W_out = rng.normal(0, 0.02, (D, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    return [V, P, q, W_out, b_out]

def forward(X, params):
    V, P, q, W_out, b_out = params
    N, d = X.shape
    # embeddings: (N, d, D)
    emb = V[X] + P[None, :, :]  # broadcasting
    # attention scores: (N, d)
    scores = np.einsum('nid,d->ni', emb, q)
    attn = softmax(scores)
    # context vector: (N, D)
    ctx = np.einsum('ni,nid->nd', attn, emb)
    # logits: (N, C)
    logits = ctx @ W_out + b_out
    return logits, ctx, attn, emb

def backward(X, y, logits, ctx, attn, emb, params, l2):
    V, P, q, W_out, b_out = params
    N, d = X.shape
    D = V.shape[1]
    C = W_out.shape[1]

    # dlogits: (N, C)
    dlogits = softmax(logits)
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N

    # dW_out, db_out
    dW_out = ctx.T @ dlogits + l2 * W_out
    db_out = dlogits.sum(axis=0)

    # dctx: (N, D)
    dctx = dlogits @ W_out.T

    # dattn, demb from ctx = sum_i attn_i * emb_i
    # dattn_i = sum_d dctx_d * emb_i_d = (dctx * emb).sum(axis=2) -> (N, d)
    dattn = np.einsum('nd,nid->ni', dctx, emb)
    # demb_i = attn_i * dctx -> (N, d, D)
    demb = attn[:, :, None] * dctx[:, None, :]

    # softmax backward on scores
    # dscores = attn * (dattn - (attn * dattn).sum(axis=1, keepdims=True))
    dscores = attn * (dattn - (attn * dattn).sum(axis=1, keepdims=True))

    # scores = emb @ q
    # dq = sum_i emb_i^T * dscores_i
    dq = np.einsum('nid,ni->d', emb, dscores)

    # demb from scores: demb_scores_i = dscores_i * q
    demb += dscores[:, :, None] * q[None, None, :]

    # emb = V[X] + P
    # dV: accumulate over positions
    dV = np.zeros_like(V)
    for i in range(d):
        np.add.at(dV, X[:, i], demb[:, i, :])
    dV += l2 * V

    # dP: sum over batch
    dP = demb.sum(axis=0) + l2 * P

    return [dV, dP, dq, dW_out, db_out]

def train_epoch(X, y, params, lr, batch, l2, rng, opt_state):
    N = X.shape[0]
    order = rng.permutation(N)
    total_loss = 0.0
    for s in range(0, N, batch):
        idx = order[s:s+batch]
        xb, yb = X[idx], y[idx]
        logits, ctx, attn, emb = forward(xb, params)
        loss = cross_entropy_loss(logits, yb)
        total_loss += loss * len(yb)
        grads = backward(xb, yb, logits, ctx, attn, emb, params, l2)
        # Adam update
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = opt_state[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            t = opt_state[-1] if i == len(params)-1 else opt_state[i+2][2]  # hack: store t separately
        # simpler: keep global step
    return total_loss / N

def evaluate(X, y, params, batch=1024):
    N = X.shape[0]
    correct = 0
    total_loss = 0.0
    for s in range(0, N, batch):
        xb, yb = X[s:s+batch], y[s:s+batch]
        logits, _, _, _ = forward(xb, params)
        total_loss += cross_entropy_loss(logits, yb) * len(yb)
        correct += (logits.argmax(axis=1) == yb).sum()
    return total_loss / N, correct / N

def pack_weights(params, d, D, C):
    V, P, q, W_out, b_out = params
    magic = 0x4154544E  # "ATTN"
    header = struct.pack("<4i", magic, d, D, C)
    body = (V.astype("<f4").tobytes() +
            P.astype("<f4").tobytes() +
            q.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() +
            b_out.astype("<f4").tobytes())
    return header + body

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    N = X.shape[0]
    split = int(0.8 * N)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc, best_cfg, best_params = -1, None, None
    for cfg in GRID:
        D = cfg["D"]
        rng = np.random.default_rng(SEED)
        params = init_params(D, C, rng)
        opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        global_step = 0
        for epoch in range(cfg["epochs_grid"]):
            order = rng.permutation(len(X_train))
            for s in range(0, len(X_train), cfg["batch"]):
                idx = order[s:s+cfg["batch"]]
                xb, yb = X_train[idx], y_train[idx]
                logits, ctx, attn, emb = forward(xb, params)
                grads = backward(xb, yb, logits, ctx, attn, emb, params, cfg["l2"])
                global_step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m, v = opt_state[i]
                    m *= 0.9; m += 0.1 * g
                    v *= 0.999; v += 0.001 * g * g
                    m_hat = m / (1 - 0.9 ** global_step)
                    v_hat = v / (1 - 0.999 ** global_step)
                    p -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
        _, acc = evaluate(X_val, y_val, params)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, [p.copy() for p in params]

    # retrain on full data
    cfg = best_cfg
    D = cfg["D"]
    rng = np.random.default_rng(SEED)
    params = best_params
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    global_step = 0
    for epoch in range(cfg["epochs_full"]):
        order = rng.permutation(N)
        for s in range(0, N, cfg["batch"]):
            idx = order[s:s+cfg["batch"]]
            xb, yb = X[idx], y[idx]
            logits, ctx, attn, emb = forward(xb, params)
            grads = backward(xb, yb, logits, ctx, attn, emb, params, cfg["l2"])
            global_step += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = opt_state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** global_step)
                v_hat = v / (1 - 0.999 ** global_step)
                p -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = pack_weights(params, d, D, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)256 * D + (long)16 * D + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *V = ptr; ptr += 256 * D;
    const float *P = ptr; ptr += 16 * D;
    const float *q = ptr; ptr += D;
    const float *W_out = ptr; ptr += D * C;
    const float *b_out = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * d);
    float *attn = malloc(sizeof(float) * d);
    float *ctx = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embeddings: emb[j] = V[xi[j]] + P[j]
        for (int j = 0; j < d; j++) {
            const float *v = V + (long)xi[j] * D;
            const float *p = P + (long)j * D;
            float *e = emb + (long)j * D;
            for (int k = 0; k < D; k++) e[k] = v[k] + p[k];
        }

        // attention scores: scores[j] = dot(emb[j], q)
        for (int j = 0; j < d; j++) {
            float sum = 0.0f;
            const float *e = emb + (long)j * D;
            for (int k = 0; k < D; k++) sum += e[k] * q[k];
            scores[j] = sum;
        }

        // softmax
        float max_s = scores[0];
        for (int j = 1; j < d; j++) if (scores[j] > max_s) max_s = scores[j];
        float sum_exp = 0.0f;
        for (int j = 0; j < d; j++) {
            attn[j] = expf(scores[j] - max_s);
            sum_exp += attn[j];
        }
        for (int j = 0; j < d; j++) attn[j] /= sum_exp;

        // context vector: ctx = sum_j attn[j] * emb[j]
        for (int k = 0; k < D; k++) ctx[k] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)j * D;
            float a = attn[j];
            for (int k = 0; k < D; k++) ctx[k] += a * e[k];
        }

        // logits = ctx @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int k = 0; k < D; k++) sum += ctx[k] * W_out[(long)k * C + c];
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