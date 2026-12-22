```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which is crucial for tabular data with mixed ordinal/categorical features. A shared-embedding FM with class-specific linear terms should outperform linear models and match GBDT accuracy (0.8664) at lower inference cost due to O(d*k) interaction computation (d=14, k≤12). If dev accuracy ≤0.86 or instructions/item >3000, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameter grid for tuning split (last 20% of train.in)
K_GRID = [4, 8, 12]
LR_GRID = [1e-3, 3e-3, 1e-2]
SEED = 1
BATCH = 64
L2 = 1e-4
EPOCHS_TUNE = 30
EPOCHS_FULL = 100
SAMPLES = 600000
MAGIC = 0x464D3132  # "FM12"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def train_fm(X, y, C, d, k, lr, epochs, rng, X_val=None, y_val=None):
    n = X.shape[0]
    # params
    bias = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    V = np.zeros((d, 256, k), np.float32)
    # He init for V
    V[:] = rng.uniform(-1, 1, V.shape).astype(np.float32) * math.sqrt(2.0 / k)
    # Adam state
    params = [bias, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)
            # forward
            logits = np.zeros((B, C), np.float32)
            S = np.zeros((B, k), np.float32)
            Q = np.zeros((B, k), np.float32)
            emb = np.zeros((B, d, k), np.float32)
            for i in range(B):
                for j in range(d):
                    v = V[j, xb[i, j]]
                    emb[i, j] = v
                    S[i] += v
                    Q[i] += v * v
            inter = 0.5 * (np.sum(S * S, axis=1) - np.sum(Q, axis=1))
            for c in range(C):
                lin = np.sum(w[c, np.arange(d), xb], axis=1)
                logits[:, c] = bias[c] + lin + inter
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B
            # backward
            dbias = grad_logits.sum(axis=0)
            dw = np.zeros_like(w)
            for c in range(C):
                for j in range(d):
                    np.add.at(dw[c, j], xb[:, j], grad_logits[:, c])
            dV = np.zeros_like(V)
            dinter = grad_logits.sum(axis=1)
            for i in range(B):
                for j in range(d):
                    v = emb[i, j]
                    dV[j, xb[i, j]] += dinter[i] * (S[i] - v)
            # L2
            dbias += L2 * bias
            dw += L2 * w
            dV += L2 * V
            grads = [dbias, dw, dV]
            # Adam update
            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        if X_val is not None:
            val_acc = evaluate_fm(X_val, y_val, bias, w, V, C, d, k)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        return best_params, best_val_acc
    return params, -1.0

def evaluate_fm(X, y, bias, w, V, C, d, k):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        S = np.zeros(k, np.float32)
        Q = np.zeros(k, np.float32)
        linear = np.zeros(C, np.float32)
        for j in range(d):
            v = V[j, X[i, j]]
            S += v
            Q += v * v
            for c in range(C):
                linear[c] += w[c, j, X[i, j]]
        inter = 0.5 * (np.dot(S, S) - np.sum(Q))
        logits = bias + linear + inter
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20%
    n_tune = n // 5
    X_train, X_tune = X[:-n_tune], X[-n_tune:]
    y_train, y_tune = y[:-n_tune], y[-n_tune:]

    rng = np.random.default_rng(SEED)
    best_k, best_lr = K_GRID[0], LR_GRID[0]
    best_val = -1.0
    for k in K_GRID:
        for lr in LR_GRID:
            # use a deterministic sub-seed for each config
            cfg_rng = np.random.default_rng(SEED + k*100 + int(lr*10000))
            params, val_acc = train_fm(X_train, y_train, C, d, k, lr, EPOCHS_TUNE, cfg_rng, X_tune, y_tune)
            if val_acc > best_val:
                best_val = val_acc
                best_k, best_lr = k, lr
    # final training on all data
    final_rng = np.random.default_rng(SEED)
    final_params, _ = train_fm(X, y, C, d, best_k, best_lr, EPOCHS_FULL, final_rng)
    bias, w, V = final_params

    # write weights.bin
    out = struct.pack("<4i", MAGIC, d, best_k, C)
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 128) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L*(C + C*d*256 + d*256*k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *bias = (const float*)(hd + 4);
    const float *w = bias + C;
    const float *V = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * k);
    float *Q = malloc(sizeof(float) * k);
    float linear[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        linear[0] = bias[0]; linear[1] = bias[1];
        for (int l = 0; l < k; l++) { S[l] = 0.0f; Q[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            linear[0] += w[0 * d * 256 + j * 256 + val];
            linear[1] += w[1 * d * 256 + j * 256 + val];
            const float *v = V + (long)j * 256 * k + (long)val * k;
            for (int l = 0; l < k; l++) {
                float vv = v[l];
                S[l] += vv;
                Q[l] += vv * vv;
            }
        }
        float S_dot_S = 0.0f, sum_Q = 0.0f;
        for (int l = 0; l < k; l++) {
            S_dot_S += S[l] * S[l];
            sum_Q += Q[l];
        }
        float inter = 0.5f * (S_dot_S - sum_Q);
        float logit0 = linear[0] + inter;
        float logit1 = linear[1] + inter;
        unsigned char best = (logit1 > logit0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```