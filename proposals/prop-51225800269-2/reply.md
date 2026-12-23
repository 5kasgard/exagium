```hypothesis
Family: pos-embed (positional embedding + optional ReLU head).  
Why: Anomalies are local in time (spike, level shift, frequency change). Label-linear uses shared per-byte embeddings, losing position information. Position-specific embeddings let the model learn "at index 10, value 200 is anomalous" etc., while staying linear in compute (64*W adds/item).  
Failure: If dev accuracy does not beat label-linear by ≥0.5% (absolute) the extra parameters are not justified.
```

```python
"""Positional embedding model for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x50454D31, d, W, H, C; float32 embeddings[d][256][W], b1[W];
if H>0: float32 W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
W = 8        # embedding dimension
H = 16       # hidden size (0 for linear)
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Embeddings: [d, 256, W] initialized with Glorot uniform
    scale = math.sqrt(6.0 / (256 + W))
    E = rng.uniform(-scale, scale, (d, 256, W)).astype(np.float32)
    b1 = np.zeros(W, np.float32)

    if H:
        W2 = rng.uniform(-math.sqrt(6.0 / W), math.sqrt(6.0 / W), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [E, b1, W2, b2]
    else:
        # Linear: output weights from embeddings to classes
        W_out = np.zeros((W, C), np.float32)
        b_out = np.zeros(C, np.float32)
        params = [E, b1, W_out, b_out]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    step = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            if step >= max_steps:
                break
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward: accumulate embeddings
            # xb: [B, d] uint8
            # E: [d, 256, W]
            # We want acc = b1 + sum_j E[j, xb[:,j], :]
            B = xb.shape[0]
            acc = np.tile(b1, (B, 1))  # [B, W]
            for j in range(d):
                acc += E[j, xb[:, j]]
            if H:
                hidden = np.maximum(acc, 0)  # ReLU
                logits = hidden @ params[2] + params[3]
                grads_logits = softmax_grad(logits, yb)
                grad_hidden = grads_logits @ params[2].T
                grad_hidden *= (acc > 0)
                # Gradients for E, b1
                grad_E = np.zeros_like(E)
                grad_b1 = grad_hidden.sum(axis=0)
                for j in range(d):
                    # For each position, scatter-add
                    np.add.at(grad_E[j], xb[:, j], grad_hidden)
                grad_W2 = hidden.T @ grads_logits + L2 * params[2]
                grad_b2 = grads_logits.sum(axis=0)
                grads = [grad_E, grad_b1, grad_W2, grad_b2]
            else:
                logits = acc @ params[2] + params[3]
                grads_logits = softmax_grad(logits, yb)
                grad_acc = grads_logits
                grad_E = np.zeros_like(E)
                grad_b1 = grad_acc.sum(axis=0)
                for j in range(d):
                    np.add.at(grad_E[j], xb[:, j], grad_acc)
                grad_W_out = acc.T @ grads_logits + L2 * params[2]
                grad_b_out = grads_logits.sum(axis=0)
                grads = [grad_E, grad_b1, grad_W_out, grad_b_out]

            step += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** step)
                v_hat = v / (1 - 0.999 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        if step >= max_steps:
            break

    # Pack weights
    # Magic, d, W, H, C
    out = struct.pack("<5i", 0x50454D31, d, W, H, C)
    out += E.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    else:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Positional embedding model inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x50454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], W = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : (long)W * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *b1 = E + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)(H ? H * C : W * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, W * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += e[w];
        }
        const float *sc = acc;
        if (H) {
            for (int h = 0; h < H; h++) hidden[h] = acc[h] > 0.0f ? acc[h] : 0.0f;
            for (int c = 0; c < C; c++) scores[c] = b2[c];
            for (int h = 0; h < H; h++) {
                float hv = hidden[h];
                for (int c = 0; c < C; c++) scores[c] += hv * W2[(long)h * C + c];
            }
            sc = scores;
        } else {
            for (int c = 0; c < C; c++) scores[c] = b2[c];
            for (int w = 0; w < W; w++) {
                float aw = acc[w];
                for (int c = 0; c < C; c++) scores[c] += aw * W2[(long)w * C + c];
            }
            sc = scores;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```