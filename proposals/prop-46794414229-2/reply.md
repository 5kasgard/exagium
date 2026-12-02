```hypothesis
Family: label-emb-mlp. Learns a per-feature embedding (dim 8) for all 256 possible values, concatenates them, and passes through a small ReLU hidden layer (16 units) before the output. This low‑rank factorization captures feature interactions better than a linear model while keeping inference fast. Expect dev accuracy > 0.855 (beating label‑linear's 0.8524) with instruction count around 2k/item. If dev accuracy ≤ 0.855 the extra complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on the tuning split, last 20% of train.in)
E = 8          # embedding dimension per feature
H = 16         # hidden layer size (0 for linear)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: one 256×E table per feature
    embed = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)

    if H:
        W1 = rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [embed, W1, b1, W2, b2]
    else:
        W_out = rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, C)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [embed, W_out, b_out]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]

            # Embedding lookup: concatenate per‑feature embeddings
            emb_parts = [embed[j, xb[:, j], :] for j in range(d)]  # each (batch, E)
            flat = np.concatenate(emb_parts, axis=1)               # (batch, d*E)

            if H:
                h = flat @ W1 + b1
                h_relu = np.maximum(h, 0)
                logits = h_relu @ W2 + b2

                # Softmax cross‑entropy gradient
                logits_max = logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits - logits_max)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                probs[np.arange(len(yb)), yb] -= 1.0
                grad_logits = probs / len(yb)                     # (batch, C)

                # Output layer
                grad_W2 = h_relu.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(axis=0)

                # Hidden layer
                grad_h_relu = grad_logits @ W2.T
                grad_h = grad_h_relu * (h > 0)
                grad_W1 = flat.T @ grad_h + L2 * W1
                grad_b1 = grad_h.sum(axis=0)

                # Embeddings
                grad_flat = grad_h @ W1.T                          # (batch, d*E)
                grad_emb = grad_flat.reshape(len(idx), d, E)       # (batch, d, E)
                grad_embed = np.zeros_like(embed)
                for j in range(d):
                    np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j, :])
                grad_embed += L2 * embed

                grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                logits = flat @ W_out + b_out
                logits_max = logits.max(axis=1, keepdims=True)
                exp_logits = np.exp(logits - logits_max)
                probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                probs[np.arange(len(yb)), yb] -= 1.0
                grad_logits = probs / len(yb)

                grad_W_out = flat.T @ grad_logits + L2 * W_out
                grad_b_out = grad_logits.sum(axis=0)
                grad_flat = grad_logits @ W_out.T
                grad_emb = grad_flat.reshape(len(idx), d, E)
                grad_embed = np.zeros_like(embed)
                for j in range(d):
                    np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j, :])
                grad_embed += L2 * embed

                grads = [grad_embed, grad_W_out, grad_b_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, E, H, C, then embed, then hidden/output layers
    magic = 0x454D424C
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    if H:
        out += params[1].astype("<f4").tobytes()  # W1
        out += params[2].astype("<f4").tobytes()  # b1
        out += params[3].astype("<f4").tobytes()  # W2
        out += params[4].astype("<f4").tobytes()  # b2
    else:
        out += params[1].astype("<f4").tobytes()  # W_out
        out += params[2].astype("<f4").tobytes()  # b_out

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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24&255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    long expected = 20;                      // 5 int32
    long embed_size = (long)d * 256 * E;
    expected += embed_size * 4;
    float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL, *W_out = NULL, *b_out = NULL;
    if (H) {
        long hidden_w = (long)d * E * H;
        long hidden_b = H;
        long out_w = (long)H * C;
        long out_b = C;
        expected += (hidden_w + hidden_b + out_w + out_b) * 4;
    } else {
        long out_w = (long)d * E * C;
        long out_b = C;
        expected += (out_w + out_b) * 4;
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *embed = (float *)(wb + 20);
    float *p = embed + embed_size;
    if (H) {
        W1 = p; p += (long)d * E * H;
        b1 = p; p += H;
        W2 = p; p += (long)H * C;
        b2 = p;
    } else {
        W_out = p; p += (long)d * E * C;
        b_out = p;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + (long)j * E, e, E * sizeof(float));
        }
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int idx = 0; idx < d*E; idx++)
                    sum += concat[idx] * W1[(long)idx * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++)
                    sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int idx = 0; idx < d*E; idx++)
                    sum += concat[idx] * W_out[(long)idx * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```