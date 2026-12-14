```hypothesis
We propose a residual MLP with position-specific byte embeddings (label-resmlp). The model sums learned embeddings for each of the 16 context positions, then passes the result through two residual ReLU layers (with skip connections) before a final linear projection to 65 classes. Residual connections allow deeper nonlinear processing without degradation, while position-specific embeddings capture sequential structure better than the linear model. We expect it to exceed Kneser-Ney's 0.5157 dev accuracy because it learns longer-range dependencies and nonlinear interactions. If dev accuracy is below 0.45, the hypothesis fails.
```
```python
"""Residual MLP with position-specific byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x5245534D, d, E, C, L; float32 embeddings[d][256][E];
for each layer: W[E][E], b[E]; then W_out[E][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

E = 64          # embedding / hidden size
L = 2           # number of residual layers
SEED = 1
LR = 3e-3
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

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # embeddings: d x 256 x E
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # residual layers
    Ws = []
    bs = []
    for _ in range(L):
        W = (rng.normal(0, math.sqrt(2.0 / E), (E, E))).astype(np.float32)
        b = np.zeros(E, np.float32)
        Ws.append(W); bs.append(b)

    # output layer
    W_out = (rng.normal(0, math.sqrt(2.0 / E), (E, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb] + Ws + bs + [W_out, b_out]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    idx_all = np.arange(n)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            h = np.zeros((bsz, E), np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]
            acts = [h.copy()]
            for l in range(L):
                h = np.maximum(h @ Ws[l] + bs[l], 0) + acts[-1]
                acts.append(h.copy())
            logits = h @ W_out + b_out

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz

            # backward
            grad_W_out = acts[-1].T @ probs
            grad_b_out = probs.sum(axis=0)
            grad_h = probs @ W_out.T

            grad_Ws = [None] * L
            grad_bs = [None] * L
            for l in reversed(range(L)):
                # grad through residual and ReLU
                grad_pre = grad_h * (acts[l+1] > 0)  # acts[l+1] is post-ReLU, but we need pre-ReLU? Actually acts[l+1] = relu(...) + acts[l]
                # The derivative of relu(x) + acts[l] w.r.t x is (relu(x) > 0). Since acts[l+1] - acts[l] = relu(x), we can use acts[l+1] > acts[l]? Simpler: store pre-activation.
                # We'll recompute pre-activation for correctness.
                # But we can store pre-activations during forward. Let's change forward to store pre-activations.
                pass

    # The above backward is incomplete; we need a correct implementation.
    # Let's rewrite the training loop with proper storage of pre-activations.

    # Re-initialize for clarity
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    Ws = [(rng.normal(0, math.sqrt(2.0 / E), (E, E))).astype(np.float32) for _ in range(L)]
    bs = [np.zeros(E, np.float32) for _ in range(L)]
    W_out = (rng.normal(0, math.sqrt(2.0 / E), (E, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb] + Ws + bs + [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward with stored pre-activations
            h = np.zeros((bsz, E), np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]
            pre_acts = []
            post_acts = [h.copy()]
            for l in range(L):
                pre = h @ Ws[l] + bs[l]
                pre_acts.append(pre)
                h = np.maximum(pre, 0) + post_acts[-1]
                post_acts.append(h.copy())
            logits = h @ W_out + b_out

            # loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz

            # backward
            grad_W_out = post_acts[-1].T @ probs
            grad_b_out = probs.sum(axis=0)
            grad_h = probs @ W_out.T

            grad_Ws = [None] * L
            grad_bs = [None] * L
            for l in reversed(range(L)):
                # gradient through residual: h_{l+1} = relu(pre_l) + h_l
                # grad_pre = grad_h * (pre_l > 0)
                grad_pre = grad_h * (pre_acts[l] > 0)
                grad_Ws[l] = post_acts[l].T @ grad_pre + L2 * Ws[l]
                grad_bs[l] = grad_pre.sum(axis=0)
                grad_h = grad_pre @ Ws[l].T + grad_h  # residual connection passes gradient unchanged

            # embedding gradients
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # grad_h is gradient w.r.t summed embeddings (post_acts[0])
                np.add.at(grad_emb[j], xb[:, j], grad_h)

            grads = [grad_emb] + grad_Ws + grad_bs + [grad_W_out, grad_b_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x5245534D
    out = struct.pack("<5i", magic, d, E, C, L)
    out += emb.astype("<f4").tobytes()
    for l in range(L):
        out += Ws[l].astype("<f4").tobytes()
        out += bs[l].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Residual MLP with position-specific byte embeddings: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x5245534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], L = hd[4];
    if (C < 1 || C > 256 || d != 16 || E <= 0 || L < 0) { fprintf(stderr, "bad header\n"); return 3; }

    long expected = 20;
    expected += (long)d * 256 * E * 4;
    expected += (long)L * (E * E + E) * 4;
    expected += (long)E * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *Ws = emb + (long)d * 256 * E;
    const float *bs = Ws + (long)L * E * E;
    const float *W_out = bs + (long)L * E;
    const float *b_out = W_out + (long)E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *pre = malloc(sizeof(float) * E);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int v = 0; v < E; v++) h[v] += e[v];
        }

        for (int l = 0; l < L; l++) {
            const float *W = Ws + (long)l * E * E;
            const float *b = bs + (long)l * E;
            for (int v = 0; v < E; v++) {
                float sum = b[v];
                for (int u = 0; u < E; u++) sum += h[u] * W[(long)u * E + v];
                pre[v] = sum;
            }
            for (int v = 0; v < E; v++) {
                float relu = pre[v] > 0.0f ? pre[v] : 0.0f;
                h[v] = h[v] + relu;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int v = 0; v < E; v++) sum += h[v] * W_out[(long)v * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(pre); free(logits);
    return 0;
}
```