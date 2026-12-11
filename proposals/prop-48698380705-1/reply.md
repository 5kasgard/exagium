```hypothesis
We propose label-gru: a gated recurrent unit (GRU) that reads the 16-byte context as a sequence. Unlike bag-of-features models, it captures sequential dependencies and long-range interactions via learned gating. With a small embedding (32) and hidden size (64), it has ~30k parameters, trained with Adam. It should exceed the Kneser-Ney baseline (0.5157) by learning distributed representations and nonlinear dynamics. If dev accuracy stays below 0.50, the model is insufficiently expressive or poorly optimized.
```

```python
"""label-gru: GRU sequence model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E, H, C = 32, 64, 65
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-5, 64, 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def cross_entropy_loss(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 16 and card["classes"] == C

    rng = np.random.default_rng(SEED)
    # Parameters
    emb = (rng.uniform(-0.1, 0.1, (256, E))).astype(np.float32)
    W_z = (rng.uniform(-0.1, 0.1, (E + H, H)) * math.sqrt(2.0 / (E + H))).astype(np.float32)
    W_r = (rng.uniform(-0.1, 0.1, (E + H, H)) * math.sqrt(2.0 / (E + H))).astype(np.float32)
    W_h = (rng.uniform(-0.1, 0.1, (E + H, H)) * math.sqrt(2.0 / (E + H))).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    W_out = (rng.uniform(-0.1, 0.1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    names = ['emb', 'W_z', 'W_r', 'W_h', 'b_z', 'b_r', 'b_h', 'W_out', 'b_out']
    param_dict = dict(zip(names, params))

    # Adam state
    m = {k: np.zeros_like(v) for k, v in param_dict.items()}
    v = {k: np.zeros_like(v) for k, v in param_dict.items()}
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward pass, store intermediates
            h = np.zeros((bs, H), np.float32)
            hs = [h.copy()]
            zs, rs, h_tildes, concats, concat_rs = [], [], [], [], []
            for step in range(d):
                x_emb = param_dict['emb'][xb[:, step]]  # (bs, E)
                concat = np.concatenate([h, x_emb], axis=1)  # (bs, E+H)
                z = sigmoid(concat @ param_dict['W_z'] + param_dict['b_z'])
                r = sigmoid(concat @ param_dict['W_r'] + param_dict['b_r'])
                concat_r = np.concatenate([r * h, x_emb], axis=1)
                h_tilde = np.tanh(concat_r @ param_dict['W_h'] + param_dict['b_h'])
                h = (1 - z) * h + z * h_tilde

                hs.append(h.copy())
                zs.append(z); rs.append(r); h_tildes.append(h_tilde)
                concats.append(concat); concat_rs.append(concat_r)

            logits = h @ param_dict['W_out'] + param_dict['b_out']
            loss, dlogits = cross_entropy_loss(logits, yb)

            # Backward pass
            grads = {k: np.zeros_like(v) for k, v in param_dict.items()}
            # Output layer
            grads['W_out'] = hs[-1].T @ dlogits + L2 * param_dict['W_out']
            grads['b_out'] = dlogits.sum(axis=0)
            dh = dlogits @ param_dict['W_out'].T

            # GRU backward through time
            for step in reversed(range(d)):
                z, r, h_tilde = zs[step], rs[step], h_tildes[step]
                concat, concat_r = concats[step], concat_rs[step]
                h_prev = hs[step]
                h_cur = hs[step + 1]

                # dh = dh from above + dh from next step (already accumulated)
                # Gradients for h_tilde, z, r
                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)
                dr = np.zeros_like(r)
                # dh_prev gets contributions from (1-z), from z*h_tilde via r, and from concat_r
                dh_prev = dh * (1 - z)

                # Backprop through tanh
                dtanh = dh_tilde * (1 - h_tilde * h_tilde)
                grads['W_h'] += concat_r.T @ dtanh + L2 * param_dict['W_h']
                grads['b_h'] += dtanh.sum(axis=0)
                dconcat_r = dtanh @ param_dict['W_h'].T

                # Split dconcat_r into d(r*h_prev) and dx_emb
                d_rh = dconcat_r[:, :H]
                dx_emb_2 = dconcat_r[:, H:]

                # dr from d_rh
                dr += d_rh * h_prev
                dh_prev += d_rh * r

                # Backprop through sigmoid for r
                dr_sig = dr * r * (1 - r)
                grads['W_r'] += concat.T @ dr_sig + L2 * param_dict['W_r']
                grads['b_r'] += dr_sig.sum(axis=0)
                dconcat_r_sig = dr_sig @ param_dict['W_r'].T

                # Backprop through sigmoid for z
                dz_sig = dz * z * (1 - z)
                grads['W_z'] += concat.T @ dz_sig + L2 * param_dict['W_z']
                grads['b_z'] += dz_sig.sum(axis=0)
                dconcat_z_sig = dz_sig @ param_dict['W_z'].T

                dconcat = dconcat_z_sig + dconcat_r_sig
                # Split dconcat into dh_prev and dx_emb
                dh_prev += dconcat[:, :H]
                dx_emb_1 = dconcat[:, H:]

                dx_emb = dx_emb_1 + dx_emb_2
                # Embedding gradients
                np.add.at(grads['emb'], xb[:, step], dx_emb)

                dh = dh_prev  # pass to previous step

            # Adam update
            t += 1
            for k in param_dict:
                g = grads[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                m_hat = m[k] / (1 - 0.9 ** t)
                v_hat = v[k] / (1 - 0.999 ** t)
                param_dict[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5i", magic, d, E, H, C)
    order = ['emb', 'W_z', 'W_r', 'W_h', 'b_z', 'b_r', 'b_h', 'W_out', 'b_out']
    for k in order:
        out += param_dict[k].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *emb = p; p += 256 * E;
    float *W_z = p; p += (E + H) * H;
    float *W_r = p; p += (E + H) * H;
    float *W_h = p; p += (E + H) * H;
    float *b_z = p; p += H;
    float *b_r = p; p += H;
    float *b_h = p; p += H;
    float *W_out = p; p += H * C;
    float *b_out = p; p += C;

    long expected = 20 + 4L * (256 * E + 3 * (E + H) * H + 3 * H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((E + H) * sizeof(float));
    float *concat_r = malloc((E + H) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            float *x_emb = emb + xi[step] * E;
            // concat = [h, x_emb]
            memcpy(concat, h, H * sizeof(float));
            memcpy(concat + H, x_emb, E * sizeof(float));

            // z = sigmoid(concat @ W_z + b_z)
            float *z = concat_r; // reuse concat_r as temporary for z (size H)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * W_z[k * H + j];
                z[j] = sigmoid(sum);
            }

            // r = sigmoid(concat @ W_r + b_r)
            float *r = logits; // reuse logits as temporary for r (size H)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * W_r[k * H + j];
                r[j] = sigmoid(sum);
            }

            // concat_r = [r * h, x_emb]
            for (int j = 0; j < H; j++) concat_r[j] = r[j] * h[j];
            memcpy(concat_r + H, x_emb, E * sizeof(float));

            // h_tilde = tanh(concat_r @ W_h + b_h)
            float *h_tilde = concat; // reuse concat as temporary for h_tilde (size H)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E + H; k++) sum += concat_r[k] * W_h[k * H + j];
                h_tilde[j] = tanhf(sum);
            }

            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // logits = h @ W_out + b_out
        memcpy(logits, b_out, C * sizeof(float));
        for (int j = 0; j < H; j++) {
            float hj = h[j];
            if (hj == 0.0f) continue;
            for (int c = 0; c < C; c++) logits[c] += hj * W_out[j * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(concat); free(concat_r); free(logits);
    return 0;
}
```