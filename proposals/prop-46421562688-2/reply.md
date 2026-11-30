```hypothesis
Family: label-embedmlp. Each of the 16 context positions gets a separate 256×E embedding table; the 16 E‑vectors are concatenated and passed through one ReLU hidden layer (size H) then a linear layer to 65 classes. This captures positional information and non‑linear interactions that a linear model misses. If dev accuracy does not exceed 0.34, the model fails to beat label‑linear.
```

```python
"""label-embedmlp: embedding + one ReLU layer for 16-byte context next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 8          # embedding size per position
H = 64         # hidden layer size (0 = linear on concatenated embeddings)
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 30
MAGIC = 0x454D4244  # "EMBD" little-endian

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
    # Load all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: 16 x 256 x E
    emb = (rng.normal(0, 1, (d, 256, E)) * math.sqrt(1.0 / E)).astype(np.float32)

    # First layer weights: for each position, a (E, H) block -> total (16, E, H)
    if H:
        W1 = (rng.normal(0, 1, (d, E, H)) * math.sqrt(2.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, 1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W1 = (rng.normal(0, 1, (d, E, C)) * math.sqrt(2.0 / E)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            # Embedding lookup: (bs, d, E)
            e = emb[xb]                       # shape (bs, d, E)
            e_flat = e.reshape(bs, d * E)     # (bs, d*E)

            if H:
                # h = relu(e_flat @ W1_flat + b1)  where W1_flat is (d*E, H)
                W1_flat = W1.reshape(d * E, H)
                h_pre = e_flat @ W1_flat + b1
                h = np.maximum(h_pre, 0)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yb)          # (bs, C)
                # Backprop
                grad_W2 = h.T @ g + L2 * W2
                grad_b2 = g.sum(0)
                gh = g @ W2.T
                gh[h_pre <= 0] = 0
                grad_W1_flat = e_flat.T @ gh + L2 * W1_flat
                grad_b1 = gh.sum(0)
                # Embedding gradients: need to scatter-add per position
                # gh shape (bs, H) -> we have grad_W1_flat (d*E, H)
                # For each position j, grad_emb[j] = xb[:,j] indices, accumulate gh * W1[j]? Wait, gradient wrt embedding e_j is gh @ W1[j].T
                # Actually, e_flat @ W1_flat: for each position j, e_j (bs,E) @ W1[j] (E,H) contributes to h_pre.
                # So grad_e_j = gh @ W1[j].T  (bs, E)
                # We'll compute per position.
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    grad_e = gh @ W1[j].T          # (bs, E)
                    # scatter-add into grad_emb[j] at indices xb[:,j]
                    np.add.at(grad_emb[j], xb[:, j], grad_e)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W1_flat.reshape(d, E, H), grad_b1, grad_W2, grad_b2]
            else:
                # Linear on concatenated embeddings
                W1_flat = W1.reshape(d * E, C)
                logits = e_flat @ W1_flat + b1
                g = softmax_grad(logits, yb)          # (bs, C)
                grad_W1_flat = e_flat.T @ g + L2 * W1_flat
                grad_b1 = g.sum(0)
                # Embedding gradients
                grad_emb = np.zeros_like(emb)
                for j in range(d):
                    grad_e = g @ W1[j].T              # (bs, E)
                    np.add.at(grad_emb[j], xb[:, j], grad_e)
                grad_emb += L2 * emb
                grads = [grad_emb, grad_W1_flat.reshape(d, E, C), grad_b1]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: magic, d, E, H, C, embeddings (d*256*E), W1 (d*E*H or d*E*C), b1 (H or C), [W2, b2 if H]
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    if H:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected weight size
    long emb_count = (long)d * 256 * E;
    long W1_count = (long)d * E * (H ? H : C);
    long b1_count = H ? H : C;
    long W2_count = H ? (long)H * C : 0;
    long b2_count = H ? C : 0;
    long expected = 20 + 4L * (emb_count + W1_count + b1_count + W2_count + b2_count);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_count;
    const float *b1 = W1 + W1_count;
    const float *W2 = H ? b1 + b1_count : NULL;
    const float *b2 = H ? W2 + W2_count : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings into a temporary buffer (size d*E)
        // But we can accumulate directly into hidden (or scores if H=0)
        if (H) {
            for (int h = 0; h < H; h++) hidden[h] = b1[h];
        } else {
            for (int c = 0; c < C; c++) scores[c] = b1[c];
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = emb + ((long)j * 256 + v) * E;   // embedding for position j, value v
            if (H) {
                // W1 block for position j: (E, H)
                const float *W1j = W1 + ((long)j * E * H);
                for (int h = 0; h < H; h++) {
                    float sum = 0.0f;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * W1j[(long)ee * H + h];
                    hidden[h] += sum;
                }
            } else {
                // W1 block for position j: (E, C)
                const float *W1j = W1 + ((long)j * E * C);
                for (int c = 0; c < C; c++) {
                    float sum = 0.0f;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * W1j[(long)ee * C + c];
                    scores[c] += sum;
                }
            }
        }

        if (H) {
            // ReLU
            for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
            // Output layer
            for (int c = 0; c < C; c++) scores[c] = b2[c];
            for (int h = 0; h < H; h++) {
                float hv = hidden[h];
                const float *W2h = W2 + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += hv * W2h[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```