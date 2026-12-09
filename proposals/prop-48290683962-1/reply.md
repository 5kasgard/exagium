```hypothesis
We propose a "label-gru" family: a small GRU network with per-position byte embeddings. Character-level language modeling benefits from sequential processing; a GRU can capture variable-length dependencies within the 16-byte context better than fixed-position linear models or n-grams. If dev accuracy does not exceed 0.5157 (Kneser-Ney) or inference cost is significantly higher, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding size per position
H = 64          # GRU hidden size
C = 65          # number of classes (from card)
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    embed = (rng.normal(0, 1/math.sqrt(E), size=(d, 256, E))).astype(np.float32)
    W_gru = (rng.normal(0, 1/math.sqrt(E), size=(E, 3*H))).astype(np.float32)
    U_gru = (rng.normal(0, 1/math.sqrt(H), size=(H, 3*H))).astype(np.float32)
    b_gru = np.zeros(3*H, dtype=np.float32)
    W_out = (rng.normal(0, 1/math.sqrt(H), size=(H, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [embed, W_gru, U_gru, b_gru, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p, dtype=np.float32) for p in params]
    v = [np.zeros_like(p, dtype=np.float32) for p in params]
    t = 0

    # Precompute one-hot indices for embedding gradient accumulation? We'll do direct indexing.
    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]          # (b, d)
            y_batch = y[idx]          # (b,)
            bsize = len(idx)

            # Forward
            # Embedding lookup: (b, d, E)
            embedded = np.empty((bsize, d, E), dtype=np.float32)
            for j in range(d):
                embedded[:, j, :] = embed[j, x_batch[:, j], :]

            h = np.zeros((bsize, H), dtype=np.float32)
            # Store intermediates for backprop
            hs = [h.copy()]
            zs = []
            rs = []
            h_tildes = []
            for j in range(d):
                x_t = embedded[:, j, :]          # (b, E)
                gates = x_t @ W_gru + h @ U_gru + b_gru   # (b, 3H)
                z = sigmoid(gates[:, :H])
                r = sigmoid(gates[:, H:2*H])
                h_tilde = np.tanh(gates[:, 2*H:])
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)

            logits = h @ W_out + b_out          # (b, C)
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(bsize), y_batch] + 1e-12).mean()

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(bsize), y_batch] -= 1.0
            dlogits /= bsize

            # Output layer gradients
            dW_out = hs[-1].T @ dlogits
            db_out = np.sum(dlogits, axis=0)
            dh = dlogits @ W_out.T

            # GRU gradients
            dW_gru = np.zeros_like(W_gru)
            dU_gru = np.zeros_like(U_gru)
            db_gru = np.zeros_like(b_gru)
            dembed = np.zeros_like(embed)

            for j in reversed(range(d)):
                h_prev = hs[j]
                h_cur = hs[j+1]
                z = zs[j]
                r = rs[j]
                h_tilde = h_tildes[j]
                x_t = embedded[:, j, :]

                # dh_cur is gradient wrt h at step j (after update)
                # We have dh coming from next step (or output for last step)
                # Compute gradients for this step
                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)

                da = dh_tilde * (1 - h_tilde**2)

                # Gradient wrt r * h_prev
                U_h = U_gru[:, 2*H:3*H]          # (H, H)
                d_rh = da @ U_h.T                # (b, H)
                dr = d_rh * h_prev
                dh_prev = d_rh * r

                # Direct path from (1-z)
                dh_prev += dh * (1 - z)

                # Gate gradients
                dz_gate = dz * z * (1 - z)
                dr_gate = dr * r * (1 - r)
                dgate = np.concatenate([dz_gate, dr_gate, da], axis=1)   # (b, 3H)

                # Parameter gradients
                dW_gru += x_t.T @ dgate
                dU_gru += h_prev.T @ dgate
                db_gru += np.sum(dgate, axis=0)

                # Gradients to inputs
                dx_t = dgate @ W_gru.T
                dh_prev += dgate @ U_gru.T

                # Accumulate embedding gradients
                for i in range(bsize):
                    dembed[j, x_batch[i, j], :] += dx_t[i]

                dh = dh_prev

            # L2 regularization gradients
            for p, dp in zip(params, [dembed, dW_gru, dU_gru, db_gru, dW_out, db_out]):
                if p is not db_gru and p is not db_out:  # no L2 on biases
                    dp += L2 * p

            # Adam update
            t += 1
            grads = [dembed, dW_gru, dU_gru, db_gru, dW_out, db_out]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic, d, E, H, C, then embed, W_gru, U_gru, b_gru, W_out, b_out (all float32 little-endian)
    magic = 0x4752554E  # 'NURG' (GRUN reversed)
    out = struct.pack("<5i", magic, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W_gru.astype("<f4").tobytes()
    out += U_gru.astype("<f4").tobytes()
    out += b_gru.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanhf(float x) { return tanhf(x); } /* use standard tanh */

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4752554E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20;
    expected += (size_t)d * 256 * E * sizeof(float);
    expected += (size_t)E * 3 * H * sizeof(float);
    expected += (size_t)H * 3 * H * sizeof(float);
    expected += (size_t)3 * H * sizeof(float);
    expected += (size_t)H * C * sizeof(float);
    expected += (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    float *p = (float *)(hd + 5);
    float *embed = p; p += d * 256 * E;
    float *W_gru = p; p += E * 3 * H;
    float *U_gru = p; p += H * 3 * H;
    float *b_gru = p; p += 3 * H;
    float *W_out = p; p += H * C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *gates = malloc(3 * H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *probs = malloc(C * sizeof(float));
    float *embedded = malloc(d * E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + (j * 256 + xi[j]) * E;
            memcpy(embedded + j * E, e, E * sizeof(float));
        }

        // GRU forward
        memset(h, 0, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            float *x_t = embedded + j * E;
            // gates = x_t @ W_gru + h @ U_gru + b_gru
            for (int m = 0; m < 3*H; m++) {
                float sum = b_gru[m];
                for (int e = 0; e < E; e++) sum += x_t[e] * W_gru[e * 3*H + m];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * U_gru[hh * 3*H + m];
                gates[m] = sum;
            }
            // z, r, h_tilde
            for (int hh = 0; hh < H; hh++) {
                float z = sigmoidf(gates[hh]);
                float r = sigmoidf(gates[H + hh]);
                float h_tilde = tanhf(gates[2*H + hh]);
                h[hh] = (1.0f - z) * h[hh] + z * h_tilde;
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int hh = 0; hh < H; hh++) sum += h[hh] * W_out[hh * C + c];
            logits[c] = sum;
        }

        // Softmax + argmax
        float max_logit = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > max_logit) max_logit = logits[c];
        float sum_exp = 0.0f;
        for (int c = 0; c < C; c++) {
            probs[c] = expf(logits[c] - max_logit);
            sum_exp += probs[c];
        }
        unsigned char best = 0;
        float best_prob = -1.0f;
        for (int c = 0; c < C; c++) {
            float p = probs[c] / sum_exp;
            if (p > best_prob) { best_prob = p; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }

    free(h); free(gates); free(logits); free(probs); free(embedded);
    free(wb); if (x) free(x);
    return 0;
}
```