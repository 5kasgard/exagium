```hypothesis
Family: label-gru (GRU with shared token/position embeddings). Character-level language modeling benefits from sequential processing; a small GRU captures long-range dependencies in 16-byte context better than n-grams or feedforward nets. Fixed hyperparameters (E=64, H=128) trained with Adam on all 24k sequences. If dev accuracy ≤ 0.5157 (Kneser-Ney), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 64          # embedding size
H = 128         # GRU hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]          # 65
    ctx_len = card["input"]["bytes"]  # 16

    # Mapping from byte value to class index (0..64)
    byte_to_class = {ord(c): i for i, c in enumerate(class_chars)}
    class_to_byte = {i: ord(c) for i, c in enumerate(class_chars)}

    # Load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_raw.shape[0]

    # Embedding matrix for all 256 byte values (only 65 used)
    rng = np.random.default_rng(SEED)
    embed = np.zeros((256, E), dtype=np.float32)
    for b, idx in byte_to_class.items():
        embed[b] = rng.normal(0, 0.01, E).astype(np.float32)

    pos_embed = rng.normal(0, 0.01, (ctx_len, E)).astype(np.float32)

    # GRU weights
    def xavier(in_dim, out_dim):
        return rng.uniform(-math.sqrt(6.0/(in_dim+out_dim)), math.sqrt(6.0/(in_dim+out_dim)), (in_dim, out_dim)).astype(np.float32)

    W_z = xavier(E, H); U_z = xavier(H, H); b_z = np.zeros(H, np.float32)
    W_r = xavier(E, H); U_r = xavier(H, H); b_r = np.zeros(H, np.float32)
    W_h = xavier(E, H); U_h = xavier(H, H); b_h = np.zeros(H, np.float32)

    W_out = xavier(H, C); b_out = np.zeros(C, np.float32)

    params = [embed, pos_embed, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot targets for speed
    y_onehot = np.zeros((N, C), dtype=np.float32)
    y_onehot[np.arange(N), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_raw[idx]          # (B, 16) uint8
            yb = y_onehot[idx]       # (B, C)
            B = xb.shape[0]

            # Forward: store intermediates for BPTT
            x_emb = []      # list of (B, E)
            h_list = []     # list of (B, H) after each step
            z_list = []
            r_list = []
            h_tilde_list = []
            h_prev_list = []

            h = np.zeros((B, H), dtype=np.float32)
            for step in range(ctx_len):
                x = embed[xb[:, step]] + pos_embed[step]   # (B, E)
                x_emb.append(x)
                h_prev_list.append(h.copy())

                z = sigmoid(x @ W_z + h @ U_z + b_z)
                r = sigmoid(x @ W_r + h @ U_r + b_r)
                h_tilde = np.tanh(x @ W_h + (r * h) @ U_h + b_h)
                h = (1 - z) * h + z * h_tilde

                z_list.append(z)
                r_list.append(r)
                h_tilde_list.append(h_tilde)
                h_list.append(h.copy())

            # Output logits
            logits = h @ W_out + b_out
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = (probs - yb) / B   # (B, C)

            # Gradients for output layer
            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T        # (B, H)

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            # Indices in params list:
            # 0 embed, 1 pos_embed, 2 W_z, 3 U_z, 4 b_z, 5 W_r, 6 U_r, 7 b_r, 8 W_h, 9 U_h, 10 b_h, 11 W_out, 12 b_out
            grads[11] = dW_out
            grads[12] = db_out

            # BPTT
            for step in reversed(range(ctx_len)):
                x = x_emb[step]
                h_prev = h_prev_list[step]
                z = z_list[step]
                r = r_list[step]
                h_tilde = h_tilde_list[step]
                h_cur = h_list[step]

                # dh is gradient wrt h_cur (after update)
                dh_prev = dh * (1 - z)
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z

                # h_tilde = tanh(...)
                dtanh = dh_tilde * (1 - h_tilde * h_tilde)
                # Gradients for W_h, U_h, b_h
                grads[8] += x.T @ dtanh
                grads[9] += (r * h_prev).T @ dtanh
                grads[10] += dtanh.sum(axis=0)
                # Gradient wrt x and r*h_prev
                dx = dtanh @ W_h.T
                d_rh = dtanh @ U_h.T
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                # z = sigmoid(...)
                dsig_z = dz * z * (1 - z)
                grads[2] += x.T @ dsig_z
                grads[3] += h_prev.T @ dsig_z
                grads[4] += dsig_z.sum(axis=0)
                dx += dsig_z @ W_z.T
                dh_prev += dsig_z @ U_z.T

                # r = sigmoid(...)
                dsig_r = dr * r * (1 - r)
                grads[5] += x.T @ dsig_r
                grads[6] += h_prev.T @ dsig_r
                grads[7] += dsig_r.sum(axis=0)
                dx += dsig_r @ W_r.T
                dh_prev += dsig_r @ U_r.T

                # Accumulate embedding gradients
                # x = embed[xb[:, step]] + pos_embed[step]
                # We need to scatter dx into embed and pos_embed
                # embed: for each example, add dx to row xb[i, step]
                # Use np.add.at for unbuffered accumulation
                np.add.at(grads[0], xb[:, step], dx)
                grads[1][step] += dx.sum(axis=0)

                dh = dh_prev

            # L2 regularization on weights (not biases or embeddings)
            l2_params = [2,3,5,6,8,9,11]  # W_z, U_z, W_r, U_r, W_h, U_h, W_out
            for i in l2_params:
                grads[i] += L2 * params[i]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights.bin
    # Magic: 0x47525531 ("GRU1" little-endian)
    # Order: magic, E, H, C, ctx_len
    # Then arrays in same order as params list, all float32 little-endian
    header = struct.pack("<5i", 0x47525531, E, H, C, ctx_len)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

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

static float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], ctx_len = hd[4];
    if (C != 65 || ctx_len != 16 || E != 64 || H != 128) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected sizes
    size_t embed_sz = 256 * E;
    size_t pos_sz = ctx_len * E;
    size_t W_sz = E * H;
    size_t U_sz = H * H;
    size_t b_sz = H;
    size_t Wout_sz = H * C;
    size_t bout_sz = C;
    size_t total_floats = embed_sz + pos_sz + 3*(W_sz + U_sz + b_sz) + Wout_sz + bout_sz;
    if (nw != 20 + 4L * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += embed_sz;
    const float *pos_embed = p; p += pos_sz;
    const float *W_z = p; p += W_sz;
    const float *U_z = p; p += U_sz;
    const float *b_z = p; p += b_sz;
    const float *W_r = p; p += W_sz;
    const float *U_r = p; p += U_sz;
    const float *b_r = p; p += b_sz;
    const float *W_h = p; p += W_sz;
    const float *U_h = p; p += U_sz;
    const float *b_h = p; p += b_sz;
    const float *W_out = p; p += Wout_sz;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_vec = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx_len); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < ctx_len; step++) {
            unsigned char byte = xi[step];
            // x_vec = embed[byte] + pos_embed[step]
            const float *e = embed + byte * E;
            const float *pe = pos_embed + step * E;
            for (int j = 0; j < E; j++) x_vec[j] = e[j] + pe[j];

            // z = sigmoid(x_vec @ W_z + h @ U_z + b_z)
            for (int u = 0; u < H; u++) {
                float sum = b_z[u];
                for (int j = 0; j < E; j++) sum += x_vec[j] * W_z[j * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_z[v * H + u];
                tmp[u] = sigmoid_f(sum);
            }
            // copy tmp to z (reuse tmp for z)
            float *z = tmp;

            // r = sigmoid(x_vec @ W_r + h @ U_r + b_r)
            for (int u = 0; u < H; u++) {
                float sum = b_r[u];
                for (int j = 0; j < E; j++) sum += x_vec[j] * W_r[j * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_r[v * H + u];
                tmp[u] = sigmoid_f(sum);
            }
            float *r = tmp;

            // h_tilde = tanh(x_vec @ W_h + (r * h) @ U_h + b_h)
            for (int u = 0; u < H; u++) {
                float sum = b_h[u];
                for (int j = 0; j < E; j++) sum += x_vec[j] * W_h[j * H + u];
                for (int v = 0; v < H; v++) sum += r[v] * h[v] * U_h[v * H + u];
                tmp[u] = tanh_f(sum);
            }
            float *h_tilde = tmp;

            // h = (1 - z) * h + z * h_tilde
            for (int u = 0; u < H; u++) {
                h[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            }
        }

        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```