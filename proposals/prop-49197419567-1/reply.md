```hypothesis
The label-hier-mlp family uses hierarchical embeddings (character + position) and a two-layer MLP with a residual skip connection from the flattened embeddings to the logits. It should capture positional character interactions better than one-hot linear models while remaining fast. If it fails to beat label-kn (0.5157), it shows that fixed-context MLPs cannot match explicit n-gram modeling for this task.
```

```python
"""label-hier-mlp: hierarchical embeddings + 2-layer MLP with skip connection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x48494552, d, E, H, C; then float32 arrays:
char_emb[256*E], pos_emb[d*E], W1[d*E*H], b1[H], W2[H*C], b2[C], W_skip[d*E*C], b_skip[C]."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
H = 128         # hidden size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # embeddings
    char_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    # MLP weights
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    W_skip = rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, C)).astype(np.float32)
    b_skip = np.zeros(C, np.float32)

    params = [char_emb, pos_emb, W1, b1, W2, b2, W_skip, b_skip]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute embedded inputs for all examples (n, d*E)
    X_emb = np.empty((n, d*E), np.float32)
    for j in range(d):
        X_emb[:, j*E:(j+1)*E] = char_emb[X[:, j]] + pos_emb[j]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_emb[idx]          # (B, d*E)
            yy = y[idx]             # (B,)
            # forward
            h = x @ W1 + b1         # (B, H)
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2 + x @ W_skip + b_skip  # (B, C)
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)
            # backprop
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_x = grad_h @ W1.T + grad_logits @ W_skip.T
            grad_W_skip = x.T @ grad_logits + L2 * W_skip
            grad_b_skip = grad_logits.sum(axis=0)
            # embedding gradients
            grad_char_emb = np.zeros_like(char_emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                g = grad_x[:, j*E:(j+1)*E]
                np.add.at(grad_char_emb, X[idx, j], g)
                grad_pos_emb[j] += g.sum(axis=0)
            grad_char_emb += L2 * char_emb
            grad_pos_emb += L2 * pos_emb

            grads = [grad_char_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W_skip, grad_b_skip]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x48494552, d, E, H, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-hier-mlp inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x48494552) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L*(256*E + d*E + d*E*H + H + H*C + C + d*E*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *char_emb = p; p += 256*E;
    const float *pos_emb  = p; p += d*E;
    const float *W1 = p; p += d*E*H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H*C;
    const float *b2 = p; p += C;
    const float *W_skip = p; p += d*E*C;
    const float *b_skip = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            const float *ce = char_emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            float *dst = emb + j * E;
            for (int e = 0; e < E; e++) dst[e] = ce[e] + pe[e];
        }
        // hidden = relu(emb @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + h; // column-major? W1 is (d*E, H) row-major: W1[row*H + h]
            for (int idx = 0; idx < d*E; idx++) sum += emb[idx] * w[idx * H];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // logits = hidden @ W2 + b2 + emb @ W_skip + b_skip
        for (int c = 0; c < C; c++) {
            float sum = b2[c] + b_skip[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            for (int idx = 0; idx < d*E; idx++) sum += emb[idx] * W_skip[idx * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```