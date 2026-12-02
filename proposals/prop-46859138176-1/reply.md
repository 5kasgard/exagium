```hypothesis
We propose a "label-gru" family: a character-level GRU with learned embeddings. The GRU can model sequential dependencies in the 16-byte context better than n-grams, which suffer from data sparsity for longer contexts. The recurrent structure shares parameters across positions, allowing generalization to unseen sequences. If dev accuracy does not exceed 0.52, the model fails to beat the strong n-gram baseline.
```

```python
"""label-gru: Character-level GRU for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports weights: magic 0x47525531, d, E, H, C; then float32 arrays in order:
embedding[256*E], W_r[(E+H)*H], b_r[H], W_z[(E+H)*H], b_z[H], W_n[(E+H)*H], b_n[H], W_out[H*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
EMB_DIM = 64
HIDDEN_DIM = 64
LR = 1e-3
BATCH = 64
EPOCHS = 20
L2 = 1e-5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    # GRU weights: input size = EMB_DIM + HIDDEN_DIM
    in_sz = EMB_DIM + HIDDEN_DIM
    # Xavier initialization for GRU weights
    scale = math.sqrt(6.0 / (in_sz + HIDDEN_DIM))
    W_r = (rng.uniform(-scale, scale, (in_sz, HIDDEN_DIM))).astype(np.float32)
    b_r = np.zeros(HIDDEN_DIM, np.float32)
    W_z = (rng.uniform(-scale, scale, (in_sz, HIDDEN_DIM))).astype(np.float32)
    b_z = np.zeros(HIDDEN_DIM, np.float32)
    W_n = (rng.uniform(-scale, scale, (in_sz, HIDDEN_DIM))).astype(np.float32)
    b_n = np.zeros(HIDDEN_DIM, np.float32)
    # Output layer
    W_out = (rng.uniform(-math.sqrt(6.0/HIDDEN_DIM), math.sqrt(6.0/HIDDEN_DIM), (HIDDEN_DIM, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_r, b_r, W_z, b_z, W_n, b_n, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for y? We'll do it per batch.
    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            batch_idx = indices[start:start+BATCH]
            bsz = len(batch_idx)
            xb = X_bytes[batch_idx]          # (bsz, 16) uint8
            yb = y[batch_idx]                # (bsz,)

            # Forward pass: store intermediates for backprop
            # emb_x: (bsz, 16, E)
            emb_x = emb[xb]                  # gather embeddings
            h = np.zeros((bsz, HIDDEN_DIM), np.float32)
            # Lists to store per-time-step values
            concat_list = []   # (bsz, in_sz)
            r_list = []
            z_list = []
            n_list = []
            h_prev_list = []   # h before update

            for step in range(d):
                x_t = emb_x[:, step, :]               # (bsz, E)
                concat = np.concatenate([x_t, h], axis=1)   # (bsz, in_sz)
                r = sigmoid(concat @ W_r + b_r)
                z = sigmoid(concat @ W_z + b_z)
                n_gate = np.tanh(np.concatenate([x_t, r * h], axis=1) @ W_n + b_n)
                h_new = (1 - z) * n_gate + z * h

                concat_list.append(concat)
                r_list.append(r)
                z_list.append(z)
                n_list.append(n_gate)
                h_prev_list.append(h)
                h = h_new

            # Output logits
            logits = h @ W_out + b_out                # (bsz, C)
            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= bsz

            # Backprop through output layer
            dW_out = h.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T                    # (bsz, H)

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            grads[7] = dW_out
            grads[8] = db_out

            # Backprop through time
            d_emb = np.zeros_like(emb)
            for step in reversed(range(d)):
                concat = concat_list[step]
                r = r_list[step]
                z = z_list[step]
                n_gate = n_list[step]
                h_prev = h_prev_list[step]
                x_t = emb_x[:, step, :]

                # dh is gradient w.r.t h after this step (h_new)
                # h_new = (1-z)*n + z*h_prev
                dn = dh * (1 - z)
                dz = dh * (n_gate - h_prev)
                dh_prev = dh * z

                # n_gate = tanh(concat_n @ W_n + b_n) where concat_n = [x_t, r*h_prev]
                concat_n = np.concatenate([x_t, r * h_prev], axis=1)
                dtanh = (1 - n_gate**2) * dn
                grads[5] += concat_n.T @ dtanh + L2 * W_n   # W_n
                grads[6] += dtanh.sum(axis=0)               # b_n
                dconcat_n = dtanh @ W_n.T                   # (bsz, in_sz)
                dx_t_n = dconcat_n[:, :EMB_DIM]
                drh = dconcat_n[:, EMB_DIM:]                # gradient w.r.t r*h_prev

                # z = sigmoid(concat @ W_z + b_z)
                dsig_z = z * (1 - z) * dz
                grads[3] += concat.T @ dsig_z + L2 * W_z    # W_z
                grads[4] += dsig_z.sum(axis=0)              # b_z
                dconcat_z = dsig_z @ W_z.T

                # r = sigmoid(concat @ W_r + b_r)
                dsig_r = r * (1 - r) * drh * h_prev         # (bsz, H)
                grads[1] += concat.T @ dsig_r + L2 * W_r    # W_r
                grads[2] += dsig_r.sum(axis=0)              # b_r
                dconcat_r = dsig_r @ W_r.T

                # Combine gradients for concat = [x_t, h_prev]
                dconcat = dconcat_n + dconcat_z + dconcat_r
                dx_t = dconcat[:, :EMB_DIM] + dx_t_n
                dh_prev += dconcat[:, EMB_DIM:]

                # Accumulate embedding gradients
                np.add.at(d_emb, xb[:, step], dx_t)

                dh = dh_prev  # propagate to previous step

            grads[0] = d_emb + L2 * emb  # embedding gradient with L2

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN_DIM, C)
    blob = header
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + 256 * E * 4
        + (E+H) * H * 4 * 3   // W_r, W_z, W_n
        + H * 4 * 3           // b_r, b_z, b_n
        + H * C * 4           // W_out
        + C * 4;              // b_out
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embedding = p; p += 256 * E;
    const float *W_r = p; p += (E+H) * H;
    const float *b_r = p; p += H;
    const float *W_z = p; p += (E+H) * H;
    const float *b_z = p; p += H;
    const float *W_n = p; p += (E+H) * H;
    const float *b_n = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E+H) * sizeof(float));
    float *concat_n = malloc((E+H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb = embedding + xi[step] * E;
            // concat = [emb, h]
            memcpy(concat, emb, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));

            // r = sigmoid(concat @ W_r + b_r)
            float r[H];
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * W_r[k * H + j];
                r[j] = sigmoidf(sum);
            }
            // z = sigmoid(concat @ W_z + b_z)
            float z[H];
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * W_z[k * H + j];
                z[j] = sigmoidf(sum);
            }
            // concat_n = [emb, r * h]
            memcpy(concat_n, emb, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_n[E + j] = r[j] * h[j];
            // n_gate = tanh(concat_n @ W_n + b_n)
            float n_gate[H];
            for (int j = 0; j < H; j++) {
                float sum = b_n[j];
                for (int k = 0; k < E+H; k++) sum += concat_n[k] * W_n[k * H + j];
                n_gate[j] = tanhf(sum);
            }
            // h_new = (1-z)*n_gate + z*h
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * n_gate[j] + z[j] * h[j];
        }

        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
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