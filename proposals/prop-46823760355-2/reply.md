```hypothesis
Factorization Machine (FM) with low-rank latent vectors (k=8) on the 14 raw byte features.
Each feature has 256 categories; FM captures pairwise interactions in O(14*k) time per item.
Expected to beat linear (0.8524) by modeling feature crosses while staying faster than label-mlp16 (2325 Ir/item).
If dev accuracy ≤ 0.855 or instructions/item ≥ 1500, the model does not meet the goal.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters (tuned on the last 20% of train.in)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 16]  # latent dimensions to try

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_scores(X, params, k, C):
    """X: (N, 14) uint8. params: list per class of (w0, W[14,256], V[14,256,k])"""
    N = X.shape[0]
    scores = np.zeros((N, C), dtype=np.float32)
    for c in range(C):
        w0, W, V = params[c]
        scores[:, c] = w0
        # linear part
        for j in range(14):
            scores[:, c] += W[j, X[:, j]]
        # interaction part: 0.5 * sum_f ( (sum_i v_{i,f})^2 - sum_i v_{i,f}^2 )
        sum_f = np.zeros((N, k), dtype=np.float32)
        sum_sq_f = np.zeros((N, k), dtype=np.float32)
        for j in range(14):
            v = V[j, X[:, j], :]  # (N, k)
            sum_f += v
            sum_sq_f += v * v
        scores[:, c] += 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)
    return scores

def softmax_cross_entropy_grad(scores, y):
    """scores: (N, C), y: (N,). Returns gradient w.r.t scores: (N, C)"""
    N, C = scores.shape
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def train_fm(X, y, k, rng):
    N = X.shape[0]
    C = 2
    # init parameters per class
    params = []
    for _ in range(C):
        w0 = 0.0
        W = (rng.uniform(-0.01, 0.01, (14, 256)) * 0.01).astype(np.float32)
        V = (rng.uniform(-0.01, 0.01, (14, 256, k)) * 0.01).astype(np.float32)
        params.append([w0, W, V])
    # Adam state
    state = []
    for c in range(C):
        state.append([
            (np.zeros_like(params[c][0]), np.zeros_like(params[c][0])),  # w0
            (np.zeros_like(params[c][1]), np.zeros_like(params[c][1])),  # W
            (np.zeros_like(params[c][2]), np.zeros_like(params[c][2]))   # V
        ])
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xi, yi = X[idx], y[idx]
            # forward
            scores = fm_scores(xi, params, k, C)
            # gradient w.r.t scores
            g_scores = softmax_cross_entropy_grad(scores, yi)  # (B, C)
            # backward for each class
            for c in range(C):
                g = g_scores[:, c:c+1]  # (B,1)
                w0, W, V = params[c]
                m_w0, v_w0 = state[c][0]
                m_W, v_W = state[c][1]
                m_V, v_V = state[c][2]
                # w0 gradient
                grad_w0 = g.sum()
                # W gradient
                grad_W = np.zeros((14, 256), dtype=np.float32)
                for j in range(14):
                    np.add.at(grad_W[j], xi[:, j], g[:, 0])
                # V gradient
                grad_V = np.zeros((14, 256, k), dtype=np.float32)
                # compute sum_f for this batch
                sum_f = np.zeros((len(idx), k), dtype=np.float32)
                for j in range(14):
                    sum_f += V[j, xi[:, j], :]
                for j in range(14):
                    v = V[j, xi[:, j], :]  # (B, k)
                    # d/dV = g * (sum_f - v)  because 0.5*( (sum_f)^2 - v^2 ) -> sum_f - v
                    grad_v = g * (sum_f - v)
                    np.add.at(grad_V[j], xi[:, j], grad_v)
                # L2 regularization
                grad_w0 += L2 * w0
                grad_W += L2 * W
                grad_V += L2 * V
                # Adam update
                t += 1
                # w0
                m_w0 = 0.9 * m_w0 + 0.1 * grad_w0
                v_w0 = 0.999 * v_w0 + 0.001 * grad_w0 * grad_w0
                w0 -= LR * (m_w0 / (1 - 0.9**t)) / (np.sqrt(v_w0 / (1 - 0.999**t)) + 1e-8)
                # W
                m_W = 0.9 * m_W + 0.1 * grad_W
                v_W = 0.999 * v_W + 0.001 * grad_W * grad_W
                W -= LR * (m_W / (1 - 0.9**t)) / (np.sqrt(v_W / (1 - 0.999**t)) + 1e-8)
                # V
                m_V = 0.9 * m_V + 0.1 * grad_V
                v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
                V -= LR * (m_V / (1 - 0.9**t)) / (np.sqrt(v_V / (1 - 0.999**t)) + 1e-8)
                # store back
                params[c][0] = w0
                params[c][1] = W
                params[c][2] = V
                state[c][0] = (m_w0, v_w0)
                state[c][1] = (m_W, v_W)
                state[c][2] = (m_V, v_V)
    return params

def eval_fm(X, y, params, k):
    scores = fm_scores(X, params, k, 2)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 14)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = 4, 0.0
    for k in CANDIDATE_K:
        params = train_fm(X_train, y_train, k, rng)
        acc = eval_fm(X_tune, y_tune, params, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # final training on all data
    rng_final = np.random.default_rng(SEED)
    final_params = train_fm(X, y, best_k, rng_final)

    # write weights.bin
    # magic: 0x464D4C31 ('FML1'), d=14, k, C=2
    out = struct.pack("<4i", 0x464D4C31, 14, best_k, 2)
    for c in range(2):
        w0, W, V = final_params[c]
        out += struct.pack("<f", w0)
        out += W.astype("<f4").tobytes()
        out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16;
    for (int c = 0; c < C; c++) {
        expected += 4;                           // w0
        expected += 14 * 256 * 4;                // W
        expected += 14 * 256 * k * 4;            // V
    }
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    struct ClassParams { const float *w0; const float *W; const float *V; } cls[2];
    for (int c = 0; c < C; c++) {
        cls[c].w0 = p; p += 1;
        cls[c].W  = p; p += 14 * 256;
        cls[c].V  = p; p += 14 * 256 * k;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_f[32], sum_sq_f[32];  // k <= 32
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, rec_len); return 3; }
        float score[2];
        for (int c = 0; c < C; c++) {
            score[c] = *cls[c].w0;
            for (int f = 0; f < k; f++) sum_f[f] = sum_sq_f[f] = 0.0f;
            for (int j = 0; j < 14; j++) {
                uint8_t val = xi[j];
                score[c] += cls[c].W[j * 256 + val];
                const float *v = cls[c].V + (j * 256 + val) * k;
                for (int f = 0; f < k; f++) {
                    float vf = v[f];
                    sum_f[f] += vf;
                    sum_sq_f[f] += vf * vf;
                }
            }
            for (int f = 0; f < k; f++) score[c] += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```