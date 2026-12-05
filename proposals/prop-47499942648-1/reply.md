```hypothesis
A small feedforward network with per-position byte embeddings and one hidden ReLU layer.
Embeddings allow generalization across similar characters; the hidden layer models interactions
between context positions. This should beat Kneser-Ney on unseen n-grams while staying fast.
Failure: dev accuracy < 0.5157 or inference cost higher than label-kn.
```

```python
import json, math, struct, sys
import numpy as np

EMBED_DIM = 16
HIDDEN_SIZE = 128
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 20
SEED = 1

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
    d = card["input"]["bytes"]
    C = card["classes"]
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    embed = rng.normal(0, 0.01, size=(d, 256, EMBED_DIM)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/(d*EMBED_DIM)), size=(d*EMBED_DIM, HIDDEN_SIZE)).astype(np.float32)
    b1 = np.zeros(HIDDEN_SIZE, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/HIDDEN_SIZE), size=(HIDDEN_SIZE, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            emb = np.empty((B, d, EMBED_DIM), dtype=np.float32)
            for i in range(d):
                emb[:, i, :] = embed[i, x_batch[:, i], :]
            flat = emb.reshape(B, -1)

            hidden = flat @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W2 = hidden_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = flat.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            grad_flat = grad_hidden @ W1.T
            grad_emb = grad_flat.reshape(B, d, EMBED_DIM)

            grad_embed = np.zeros_like(embed)
            for i in range(d):
                np.add.at(grad_embed[i], x_batch[:, i], grad_emb[:, i, :])

            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
                if i not in (2, 4):
                    p -= LR * L2 * p

    magic = 0x454D424C
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_SIZE, C)
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + (long)d * 256 * E * 4 + (long)d * E * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *embed = (float *)(hd + 5);
    float *W1 = embed + (long)d * 256 * E;
    float *b1 = W1 + (long)d * E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *concat = malloc((long)d * E * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *output = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < d; p++) {
            unsigned char byte = xi[p];
            const float *emb_row = embed + ((long)p * 256 + byte) * E;
            float *dst = concat + (long)p * E;
            for (int e = 0; e < E; e++) dst[e] = emb_row[e];
        }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d * E; j++) {
                sum += concat[j] * W1[(long)j * H + h];
            }
            hidden[h] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            output[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (output[c] > output[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(concat);
    free(hidden);
    free(output);
    free(wb);
    if (x) free(x);
    return 0;
}
```