```hypothesis
Family: label-gru (GRU with embeddings). Character-level language modeling benefits from sequential processing and gating. A GRU with 64-dim embeddings and hidden state can capture long-range dependencies in 16-byte context better than n-grams. If dev accuracy <= 0.50, the model lacks capacity or overfits.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, chosen on tuning split conceptually)
EMBED_DIM = 64
HIDDEN_DIM = 64
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 80
SEED = 1
L2 = 1e-4

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale = math.sqrt(6.0 / (256 + EMBED_DIM))
    E = rng.uniform(-scale, scale, (256, EMBED_DIM)).astype(np.float32)

    def init_gru(in_dim, hidden_dim):
        scale = math.sqrt(6.0 / (in_dim + hidden_dim))
        W = rng.uniform(-scale, scale, (in_dim, hidden_dim)).astype(np.float32)
        U = rng.uniform(-scale, scale, (hidden_dim, hidden_dim)).astype(np.float32)
        b = np.zeros(hidden_dim, dtype=np.float32)
        return W, U, b

    W_z, U_z, b_z = init_gru(EMBED_DIM, HIDDEN_DIM)
    W_r, U_r, b_r = init_gru(EMBED_DIM, HIDDEN_DIM)
    W_h, U_h, b_h = init_gru(EMBED_DIM, HIDDEN_DIM)

    scale = math.sqrt(6.0 / (HIDDEN_DIM + C))
    V = rng.uniform(-scale, scale, (HIDDEN_DIM, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [E, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, V, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH_SIZE):
            idx = order[s:s + BATCH_SIZE]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            h = np.zeros((B, HIDDEN_DIM), dtype=np.float32)
            h_states = []
            x_embeds = []
            for step in range(16):
                e = E[x_batch[:, step]]
                x_embeds.append(e)

                z = 1.0 / (1.0 + np.exp(-(e @ W_z + h @ U_z + b_z)))
                r = 1.0 / (1.0 + np.exp(-(e @ W_r + h @ U_r + b_r)))
                h_tilde = np.tanh(e @ W_h + (r * h) @ U_h + b_h)
                h = (1 - z) * h + z * h_tilde
                h_states.append(h.copy())

            logits = h @ V + b_out
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()

            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            dV = h_states[-1].T @ dlogits
            db_out = dlogits.sum(axis=0)

            dh_next = dlogits @ V.T

            dW_z = np.zeros_like(W_z)
            dU_z = np.zeros_like(U_z)
            db_z = np.zeros_like(b_z)
            dW_r = np.zeros_like(W_r)
            dU_r = np.zeros_like(U_r)
            db_r = np.zeros_like(b_r)
            dW_h = np.zeros_like(W_h)
            dU_h = np.zeros_like(U_h)
            db_h = np.zeros_like(b_h)
            dE = np.zeros_like(E)

            for step in reversed(range(16)):
                h = h_states[step]
                h_prev = h_states[step - 1] if step > 0 else np.zeros((B, HIDDEN_DIM), dtype=np.float32)
                e = x_embeds[step]

                z = 1.0 / (1.0 + np.exp(-(e @ W_z + h_prev @ U_z + b_z)))
                r = 1.0 / (1.0 + np.exp(-(e @ W_r + h_prev @ U_r + b_r)))
                h_tilde = np.tanh(e @ W_h + (r * h_prev) @ U_h + b_h)

                dh = dh_next

                dh_prev = dh * (1 - z)
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z

                dtanh = dh_tilde * (1 - h_tilde ** 2)
                dW_h += e.T @ dtanh
                dU_h += (r * h_prev).T @ dtanh
                db_h += dtanh.sum(axis=0)
                de_from_h = dtanh @ W_h.T
                dr = (dtanh @ U_h.T) * h_prev
                dh_prev += (dtanh @ U_h.T) * r

                dz_sig = dz * z * (1 - z)
                dW_z += e.T @ dz_sig
                dU_z += h_prev.T @ dz_sig
                db_z += dz_sig.sum(axis=0)
                de_from_z = dz_sig @ W_z.T
                dh_prev += dz_sig @ U_z.T

                dr_sig = dr * r * (1 - r)
                dW_r += e.T @ dr_sig
                dU_r += h_prev.T @ dr_sig
                db_r += dr_sig.sum(axis=0)
                de_from_r = dr_sig @ W_r.T
                dh_prev += dr_sig @ U_r.T

                de = de_from_h + de_from_z + de_from_r
                np.add.at(dE, x_batch[:, step], de)

                dh_next = dh_prev

            # L2 regularization gradients
            for p, name in zip(params, ["E","W_z","U_z","b_z","W_r","U_r","b_r","W_h","U_h","b_h","V","b_out"]):
                if p.ndim == 2:  # weight matrices
                    if name.startswith("W") or name.startswith("U") or name == "V" or name == "E":
                        pass  # we add L2 in the update below

            grads = [dE, dW_z, dU_z, db_z, dW_r, dU_r, db_r, dW_h, dU_h, db_h, dV, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                # add L2 for weight matrices (not biases)
                if p.ndim == 2:
                    gr = gr + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_DIM, C)
    out += E.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += U_z.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += U_r.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += U_h.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + 256 * (size_t)E * 4
        + (size_t)E * H * 4 * 3
        + (size_t)H * 4 * 3
        + (size_t)E * H * 4 * 3
        + (size_t)H * 4 * 3
        + (size_t)E * H * 4 * 3
        + (size_t)H * 4 * 3
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E_emb = p; p += 256 * E;
    const float *W_z = p; p += E * H;
    const float *U_z = p; p += H * H;
    const float *b_z = p; p += H;
    const float *W_r = p; p += E * H;
    const float *U_r = p; p += H * H;
    const float *b_r = p; p += H;
    const float *W_h = p; p += E * H;
    const float *U_h = p; p += H * H;
    const float *b_h = p; p += H;
    const float *V = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *e = E_emb + xi[step] * E;
            memcpy(emb, e, E * sizeof(float));

            // z = sigmoid(emb*W_z + h*U_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += emb[k2] * W_z[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U_z[k2 * H + j];
                h_new[j] = 1.0f / (1.0f + expf(-sum));
            }
            float *z = h_new;

            // r = sigmoid(emb*W_r + h*U_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += emb[k2] * W_r[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U_r[k2 * H + j];
                h_new[j] = 1.0f / (1.0f + expf(-sum));
            }
            float *r = h_new;

            // h_tilde = tanh(emb*W_h + (r*h)*U_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += emb[k2] * W_h[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * U_h[k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            float *h_tilde = h_new;

            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }

        // logits = h*V + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * V[j * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```