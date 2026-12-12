```hypothesis
Family: label-gru (GRU over 16-byte context with byte embeddings).
Why: GRUs naturally model sequential dependencies and have been strong baselines for character-level language modeling; with 16 steps they capture n-gram statistics and longer-range patterns more effectively than bag-of-words models or fixed-order n-grams.
Failure: If dev accuracy ≤ 0.5157 (label‑kn) or inference cost > 15k instructions/item, the approach does not improve on the strong n‑gram baseline.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 20
SAMPLES = 600000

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
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    def init_weight(shape):
        return rng.normal(0, math.sqrt(2.0 / (shape[0] + shape[1])), shape).astype(np.float32)

    embed = rng.normal(0, 0.01, (256, D)).astype(np.float32)
    W_z = init_weight((D + H, H))
    W_r = init_weight((D + H, H))
    W_h = init_weight((D + H, H))
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    W_out = init_weight((H, C))
    b_out = np.zeros(C, np.float32)

    params = [embed, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = x.shape[0]

            # Forward pass
            x_emb = embed[x]                     # (B, 16, D)
            h = np.zeros((B, H), np.float32)

            # Store intermediates for backprop
            x_emb_steps = []
            h_prev_list = []
            z_list = []
            r_list = []
            h_tilde_list = []
            h_list = []

            for step in range(16):
                x_t = x_emb[:, step, :]
                x_emb_steps.append(x_t)
                h_prev_list.append(h.copy())

                concat = np.concatenate([x_t, h], axis=1)
                z_t = 1.0 / (1.0 + np.exp(-(concat @ W_z + b_z)))
                r_t = 1.0 / (1.0 + np.exp(-(concat @ W_r + b_r)))
                z_list.append(z_t)
                r_list.append(r_t)

                concat_r = np.concatenate([x_t, r_t * h], axis=1)
                h_tilde = np.tanh(concat_r @ W_h + b_h)
                h_tilde_list.append(h_tilde)

                h = (1 - z_t) * h + z_t * h_tilde
                h_list.append(h.copy())

            logits = h @ W_out + b_out

            # Loss and dlogits
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Output layer grads
            dW_out = h.T @ dlogits + 2 * L2 * W_out
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T

            # Backprop through time
            dW_z = np.zeros_like(W_z)
            dW_r = np.zeros_like(W_r)
            dW_h = np.zeros_like(W_h)
            db_z = np.zeros_like(b_z)
            db_r = np.zeros_like(b_r)
            db_h = np.zeros_like(b_h)
            dembed = np.zeros_like(embed)

            for step in reversed(range(16)):
                h_t = h_list[step]
                h_prev = h_prev_list[step]
                z_t = z_list[step]
                r_t = r_list[step]
                h_tilde = h_tilde_list[step]
                x_t = x_emb_steps[step]

                dh_tilde = dh * z_t
                dz = dh * (h_tilde - h_prev)
                dh_prev = dh * (1 - z_t)

                # h_tilde = tanh(concat_r @ W_h + b_h)
                dtanh = dh_tilde * (1 - h_tilde * h_tilde)
                concat_r = np.concatenate([x_t, r_t * h_prev], axis=1)
                dW_h += concat_r.T @ dtanh
                db_h += dtanh.sum(axis=0)
                dconcat_r = dtanh @ W_h.T
                dx_t_h = dconcat_r[:, :D]
                drh = dconcat_r[:, D:]
                dr_t = drh * h_prev
                dh_prev += drh * r_t

                # z_t = sigmoid(concat @ W_z + b_z)
                dsig_z = dz * z_t * (1 - z_t)
                concat = np.concatenate([x_t, h_prev], axis=1)
                dW_z += concat.T @ dsig_z
                db_z += dsig_z.sum(axis=0)
                dconcat_z = dsig_z @ W_z.T
                dx_t_z = dconcat_z[:, :D]
                dh_prev += dconcat_z[:, D:]

                # r_t = sigmoid(concat @ W_r + b_r)
                dsig_r = dr_t * r_t * (1 - r_t)
                dW_r += concat.T @ dsig_r
                db_r += dsig_r.sum(axis=0)
                dconcat_r = dsig_r @ W_r.T
                dx_t_r = dconcat_r[:, :D]
                dh_prev += dconcat_r[:, D:]

                dx_t = dx_t_h + dx_t_z + dx_t_r
                indices = x[:, step]
                np.add.at(dembed, indices, dx_t)

                dh = dh_prev

            # L2 gradients for params not yet regularized
            dW_z += 2 * L2 * W_z
            dW_r += 2 * L2 * W_r
            dW_h += 2 * L2 * W_h
            dembed += 2 * L2 * embed

            grads = [dembed, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, D, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size
    long expected = 20
        + 4L * (256L * D)
        + 4L * 3L * (D + H) * H
        + 4L * 3L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *p = (float *)(hd + 5);
    float *embed = p; p += 256 * D;
    float *W_z = p; p += (D + H) * H;
    float *W_r = p; p += (D + H) * H;
    float *W_h = p; p += (D + H) * H;
    float *b_z = p; p += H;
    float *b_r = p; p += H;
    float *b_h = p; p += H;
    float *W_out = p; p += H * C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate temporary buffers
    float *h = calloc(H, sizeof(float));
    float *x_t = malloc(D * sizeof(float));
    float *concat = malloc((D + H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *concat_r = malloc((D + H) * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden state to zero
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // x_t = embed[xi[step]]
            memcpy(x_t, embed + xi[step] * D, D * sizeof(float));

            // concat = [x_t, h]
            memcpy(concat, x_t, D * sizeof(float));
            memcpy(concat + D, h, H * sizeof(float));

            // z = sigmoid(concat * W_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < D + H; k++) sum += concat[k] * W_z[k * H + j];
                z[j] = sigmoid(sum);
            }

            // r = sigmoid(concat * W_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < D + H