```hypothesis
Family: label-embed-sum. Learns a 32-d embedding per byte value and 16 positional embeddings, sums them over the 16-byte context, then applies a 64-unit ReLU layer and a 65-class output layer. This captures byte similarities and positional patterns more efficiently than one-hot linear models, using ~15k parameters vs 266k for label-linear. Expect higher dev accuracy than label-linear (0.3375) with lower CPU cost. Failure: dev accuracy ≤ label-linear or instructions/item ≥ label-linear.
```

```python
"""label-embed-sum: byte embeddings + positional embeddings summed, one ReLU layer, softmax.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
H = 64          # hidden layer size (0 for linear)
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]          # d=16, C=65
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1/math.sqrt(D), (256, D))).astype(np.float32)
    pos_emb = (rng.normal(0, 1/math.sqrt(D), (d, D))).astype(np.float32)
    if H:
        W1 = (rng.normal(0, math.sqrt(2.0/D), (D, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, pos_emb, W1, b1, W2, b2]
    else:
        W_out = (rng.normal(0, math.sqrt(2.0/D), (D, C))).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [emb, pos_emb, W_out, b_out]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    idx_all = np.arange(n)

    for epoch in range(EPOCHS):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward
            # emb[xb] -> (bsz, d, D)
            emb_x = emb[xb]                       # (bsz, d, D)
            summed = emb_x + pos_emb[None, :, :]  # (bsz, d, D)
            vec = summed.sum(axis=1)              # (bsz, D)

            if H:
                hidden = np.maximum(vec @ W1 + b1, 0)   # (bsz, H)
                logits = hidden @ W2 + b2               # (bsz, C)
            else:
                logits = vec @ W_out + b_out            # (bsz, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = probs / bsz                     # (bsz, C)

            # Backward
            grads = [np.zeros_like(p) for p in params]
            if H:
                # Output layer
                grads[4] = hidden.T @ dlogits + L2 * W2   # W2
                grads[5] = dlogits.sum(axis=0)            # b2
                dhidden = dlogits @ W2.T * (hidden > 0)   # (bsz, H)
                # Hidden layer
                grads[2] = vec.T @ dhidden + L2 * W1      # W1
                grads[3] = dhidden.sum(axis=0)            # b1
                dvec = dhidden @ W1.T                     # (bsz, D)
            else:
                grads[2] = vec.T @ dlogits + L2 * W_out   # W_out
                grads[3] = dlogits.sum(axis=0)            # b_out
                dvec = dlogits @ W_out.T                  # (bsz, D)

            # Embeddings and positional embeddings
            # dvec is gradient w.r.t. summed vector (bsz, D)
            # For each position j, gradient for emb[xb[:,j]] += dvec
            # and gradient for pos_emb[j] += dvec.sum(axis=0)
            for j in range(d):
                np.add.at(grads[0], xb[:, j], dvec)          # emb
                grads[1][j] += dvec.sum(axis=0)              # pos_emb

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x31424D45 ("EMB1" little-endian)
    # int32: d, D, H, C
    # float32 arrays: emb (256*D), pos_emb (d*D), [W1 (D*H), b1 (H), W2 (H*C), b2 (C)] or [W_out (D*C), b_out (C)]
    header = struct.pack("<5i", 0x31424D45, d, D, H, C)
    out = bytearray(header)
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()  # W1
        out += params[3].astype("<f4").tobytes()  # b1
        out += params[4].astype("<f4").tobytes()  # W2
        out += params[5].astype("<f4").tobytes()  # b2
    else:
        out += params[2].astype("<f4").tobytes()  # W_out
        out += params[3].astype("<f4").tobytes()  # b_out
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-sum inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x31424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20;
    expected += 256L * D * 4;      // emb
    expected += (long)d * D * 4;   // pos_emb
    if (H) {
        expected += (long)D * H * 4;   // W1
        expected += H * 4;             // b1
        expected += (long)H * C * 4;   // W2
        expected += C * 4;             // b2
    } else {
        expected += (long)D * C * 4;   // W_out
        expected += C * 4;             // b_out
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *pos_emb = emb + 256 * D;
    const float *W1 = pos_emb + d * D;
    const float *b1 = W1 + (H ? (long)D * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (long)H * C : 0);
    const float *W_out = W1;  // same location when H=0
    const float *b_out = b1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vec = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // vec = sum_j (emb[xi[j]] + pos_emb[j])
        for (int v = 0; v < D; v++) vec[v] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * D;
            const float *p = pos_emb + j * D;
            for (int v = 0; v < D; v++) vec[v] += e[v] + p[v];
        }

        if (H) {
            // hidden = ReLU(vec @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int v = 0; v < D; v++) sum += vec[v] * W1[(long)v * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = vec @ W_out + b_out
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int v = 0; v < D; v++) sum += vec[v] * W_out[(long)v * C + c];
                logits[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```