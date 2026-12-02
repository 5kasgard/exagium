```hypothesis
Family: label-embmlp (per-position byte embeddings + one ReLU layer).  
Why: Character-level language modeling benefits from distributed representations; embeddings capture similarity between characters (e.g., vowels, punctuation) that one-hot tables cannot. A single hidden layer adds non-linear context mixing. The model is tiny (≈20k parameters) and inference is a few dot products.  
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or instructions/item ≥ label-kn (unknown, but target < 50k Ir/item).
```

```python
"""label-embmlp: per-position byte embeddings (256 per position) + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x454D424D, d, E, H, C; float32 embeddings[d][256][E],
hidden_w[d*E][H], hidden_b[H], output_w[H][C], output_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 8          # embedding dimension per position
H = 64         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 256
EPOCHS = 20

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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    hid_w = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    hid_b = np.zeros(H, np.float32)
    out_w = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    out_b = np.zeros(C, np.float32)

    params = [emb, hid_w, hid_b, out_w, out_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute indices for gathering embeddings
    pos_idx = np.arange(d, dtype=np.int32)
    byte_idx = X_bytes.astype(np.int32)  # (n, d)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = byte_idx[idx]          # (b, d)
            yy = y[idx]                 # (b,)
            bsz = len(yy)

            # Forward
            # Gather embeddings: (b, d, E)
            e = emb[pos_idx, xb]        # advanced indexing
            cat = e.reshape(bsz, d * E) # (b, d*E)
            h_pre = cat @ hid_w + hid_b # (b, H)
            h = np.maximum(h_pre, 0)
            logits = h @ out_w + out_b  # (b, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            probs /= bsz

            # Backward
            g_out_w = h.T @ probs                       # (H, C)
            g_out_b = probs.sum(axis=0)                 # (C,)
            g_h = probs @ out_w.T                       # (b, H)
            g_h_pre = g_h * (h_pre > 0)                 # ReLU grad
            g_hid_w = cat.T @ g_h_pre                   # (d*E, H)
            g_hid_b = g_h_pre.sum(axis=0)               # (H,)
            g_cat = g_h_pre @ hid_w.T                   # (b, d*E)
            g_emb = np.zeros_like(emb)
            # Scatter g_cat back to embedding positions
            g_emb_flat = g_cat.reshape(bsz, d, E)
            np.add.at(g_emb, (pos_idx, xb), g_emb_flat)

            grads = [g_emb, g_hid_w, g_hid_b, g_out_w, g_out_b]

            # Adam update with L2 on weights (not biases)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i in (0, 1, 3):  # emb, hid_w, out_w get L2
                    gr = gr + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, E, H, C)
    body = (emb.tobytes() + hid_w.tobytes() + hid_b.tobytes() +
            out_w.tobytes() + out_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *hid_w = emb + (long)d * 256 * E;
    const float *hid_b = hid_w + (long)d * E * H;
    const float *out_w = hid_b + H;
    const float *out_b = out_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(cat + j * E, e, sizeof(float) * E);
        }

        // Hidden layer: ReLU(cat @ hid_w + hid_b)
        for (int h = 0; h < H; h++) {
            float sum = hid_b[h];
            for (int k = 0; k < d * E; k++) sum += cat[k] * hid_w[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = out_b[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * out_w[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```