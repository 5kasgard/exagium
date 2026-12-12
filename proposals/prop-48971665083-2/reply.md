```hypothesis
Entity Embedding MLP: treat all 14 features as categorical, learn a small embedding (E=8) per feature value, sum them, then a tiny ReLU hidden layer (H=16) to 2-class output. This captures pairwise interactions cheaper than one-hot linear (label-linear) and should exceed 0.8524 accuracy. If dev accuracy ≤0.8524 or Ir/item >2000, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen after offline tuning on last 20% of train.in)
E = 8          # embedding dimension
H = 16         # hidden units (0 = linear)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 128
MAX_EPOCHS = 30
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Embeddings: (d, 256, E)
    Emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    if H:
        W1 = (rng.normal(0, math.sqrt(2.0/E), (E, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [Emb, W1, b1, W2, b2]
    else:
        W1 = (rng.normal(0, math.sqrt(2.0/E), (E, C))).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [Emb, W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            emb_sum = Emb[xb].sum(axis=1)                 # (B, E)
            if H:
                h = np.maximum(emb_sum @ W1 + b1, 0)      # (B, H)
                logits = h @ W2 + b2
            else:
                logits = emb_sum @ W1 + b1
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = probs / len(yb)                    # (B, C)

            if H:
                grad_W2 = h.T @ grad_out + L2 * W2
                grad_b2 = grad_out.sum(0)
                grad_h = grad_out @ W2.T
                grad_h[h <= 0] = 0
                grad_W1 = emb_sum.T @ grad_h + L2 * W1
                grad_b1 = grad_h.sum(0)
                grad_emb_sum = grad_h @ W1.T              # (B, E)
            else:
                grad_W1 = emb_sum.T @ grad_out + L2 * W1
                grad_b1 = grad_out.sum(0)
                grad_emb_sum = grad_out @ W1.T            # (B, E)

            # scatter embedding gradients
            grad_Emb = np.zeros_like(Emb)
            for j in range(d):
                np.add.at(grad_Emb[j], xb[:, j], grad_emb_sum)

            grads = [grad_Emb]
            if H:
                grads += [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grads += [grad_W1, grad_b1]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, H, C; then Emb (d*256*E), then MLP weights
    magic = 0x454D4244  # "EMBD"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += Emb.astype("<f4").tobytes()
    if H:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
        out += params[3].astype("<f4").tobytes()  # W2
        out += params[4].astype("<f4").tobytes()  # b2
    else:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    size_t emb_sz = (size_t)d * 256 * E;
    size_t mlp_sz = H ? (size_t)E * H + H + (size_t)H * C + C : (size_t)E * C + C;
    if (nw != 20 + 4L * (emb_sz + mlp_sz)) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + emb_sz;
    const float *b1 = W1 + (H ? (size_t)E * H : (size_t)E * C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (size_t)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(E, sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(emb_sum, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = Emb + ((size_t)j * 256 + xi[j]) * E;
            for (int v = 0; v < E; v++) emb_sum[v] += e[v];
        }

        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int v = 0; v < E; v++) sum += emb_sum[v] * W1[(size_t)v * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int v = 0; v < E; v++) sum += emb_sum[v] * W1[(size_t)v * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```