```hypothesis
Family: label-gru (GRU with byte embeddings). Character-level language modeling benefits from sequential processing; a small GRU can capture variable-length dependencies within the 16-byte context better than fixed-window n-grams or MLPs. The model uses an embedding layer (256→32), a GRU (32→64), and a linear output (64→65). Trained with Adam on 24k sequences. If dev accuracy ≤0.5157, the GRU does not beat modified Kneser-Ney.
```

```python
"""GRU family for next-character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: byte embedding (256→E), GRU (E→H), linear (H→C). Adam lr=3e-3, L2=1e-4, batch=128, epochs=min(100, ceil(600000/n)).
Weights format: int32 magic 0x47525531, d, E, H, C; float32 emb[256*E], Wz[E*H], Wr[E*H], Wh[E*H], Uz[H*H], Ur[H*H], Uh[H*H], bz[H], br[H], bh[H], Wy[H*C], by[C]."""
import json, math, struct, sys

import numpy as np

E, H = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 128, 600000, 100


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

    # Xavier init
    def xavier(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

    emb = xavier(256, E)
    Wz, Wr, Wh = xavier(E, H), xavier(E, H), xavier(E, H)
    Uz, Ur, Uh = xavier(H, H), xavier(H, H), xavier(H, H)
    bz = np.zeros(H, np.float32); br = np.zeros(H, np.float32); bh = np.zeros(H, np.float32)
    Wy = xavier(H, C); by = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wy, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass, store intermediates
            x_emb = emb[xb]      # (B, d, E)
            h = np.zeros((B, H), np.float32)
            h_list = []
            z_list = []
            r_list = []
            h_tilde_list = []
            h_prev_list = [np.zeros((B, H), np.float32)]

            for step in range(d):
                x = x_emb[:, step, :]          # (B, E)
                h_prev = h_list[-1] if step > 0 else np.zeros((B, H), np.float32)

                z = sigmoid(x @ Wz + h_prev @ Uz + bz)
                r = sigmoid(x @ Wr + h_prev @ Ur + br)
                h_tilde = np.tanh(x @ Wh + (r * h_prev) @ Uh + bh)
                h = (1 - z) * h_prev + z * h_tilde

                z_list.append(z)
                r_list.append(r)
                h_tilde_list.append(h_tilde)
                h_list.append(h)
                h_prev_list.append(h_prev)

            # Output logits
            logits = h @ Wy + by                # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                 # (B, C)

            # Gradients for output layer
            dWy = h.T @ dlogits                 # (H, C)
            dby = dlogits.sum(axis=0)           # (C,)
            dh_next = dlogits @ Wy.T            # (B, H)

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            g_emb, g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_Wy, g_by = grads

            g_Wy[:] = dWy
            g_by[:] = dby

            # Backprop through time
            for step in reversed(range(d)):
                x = x_emb[:, step, :]          # (B, E)
                h_prev = h_prev_list[step]
                z = z_list[step]
                r = r_list[step]
                h_tilde = h_tilde_list[step]
                h_cur = h_list[step]

                # Gradient wrt h_cur comes from dh_next (from above) plus from next step (already in dh_next)
                dh = dh_next

                # h = (1-z)*h_prev + z*h_tilde
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                # h_tilde = tanh(x@Wh + (r*h_prev)@Uh + bh)
                dtanh = dh_tilde * (1 - h_tilde * h_tilde)
                g_Wh += x.T @ dtanh
                g_Uh += (r * h_prev).T @ dtanh
                g_bh += dtanh.sum(axis=0)
                dx_Wh = dtanh @ Wh.T
                d_rh = dtanh @ Uh.T

                # r*h_prev
                dr = d_rh * h_prev
                dh_prev_rh = d_rh * r

                # z = sigmoid(x@Wz + h_prev@Uz + bz)
                dz_sig = dz * z * (1 - z)
                g_Wz += x.T @ dz_sig
                g_Uz += h_prev.T @ dz_sig
                g_bz += dz_sig.sum(axis=0)
                dx_Wz = dz_sig @ Wz.T
                dh_prev_Uz = dz_sig @ Uz.T

                # r = sigmoid(x@Wr + h_prev@Ur + br)
                dr_sig = dr * r * (1 - r)
                g_Wr += x.T @ dr_sig
                g_Ur += h_prev.T @ dr_sig
                g_br += dr_sig.sum(axis=0)
                dx_Wr = dr_sig @ Wr.T
                dh_prev_Ur = dr_sig @ Ur.T

                # Accumulate dx for embedding
                dx = dx_Wh + dx_Wz + dx_Wr
                # Use np.add.at for embedding gradient (scatter-add)
                np.add.at(g_emb, xb[:, step], dx)

                # Total dh_prev for next iteration
                dh_next = dh_prev + dh_prev_rh + dh_prev_Uz + dh_prev_Ur

            # Add L2 regularization to weight gradients (not biases)
            for i, p in enumerate(params):
                if p.ndim == 2:  # weight matrices
                    grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, d, E, H, C)
    arrays = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wy, by]
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for arr in arrays:
            f.write(arr.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* GRU inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 20
        + 4L * (256L * E
        + 3L * (long)E * H
        + 3L * (long)H * H
        + 3L * H
        + (long)H * C
        + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Wr = p; p += E * H;
    const float *Wh = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *Uh = p; p += H * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wy = p; p += H * C;
    const float *by = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_prev = calloc(H, sizeof(float));
    float *x_vec = calloc(E, sizeof(float));
    float *z = calloc(H, sizeof(float));
    float *r = calloc(H, sizeof(float));
    float *h_tilde = calloc(H, sizeof(float));
    float *logits = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = emb + xi[step] * E;
            memcpy(x_vec, e, E * sizeof(float));

            // z = sigmoid(x*Wz + h_prev*Uz + bz)
            for (int u = 0; u < H; u++) {
                float sum = bz[u];
                for (int v = 0; v < E; v++) sum += x_vec[v] * Wz[v * H + u];
                for (int v = 0; v < H; v++) sum += h_prev[v] * Uz[v * H + u];
                z[u] = sigmoidf(sum);
            }
            // r = sigmoid(x*Wr + h_prev*Ur + br)
            for (int u = 0; u < H; u++) {
                float sum = br[u];
                for (int v = 0; v < E; v++) sum += x_vec[v] * Wr[v * H + u];
                for (int v = 0; v < H; v++) sum += h_prev[v] * Ur[v * H + u];
                r[u] = sigmoidf(sum);
            }
            // h_tilde = tanh(x*Wh + (r*h_prev)*Uh + bh)
            for (int u = 0; u < H; u++) {
                float sum = bh[u];
                for (int v = 0; v < E; v++) sum += x_vec[v] * Wh[v * H + u];
                for (int v = 0; v < H; v++) sum += (r[v] * h_prev[v]) * Uh[v * H + u];
                h_tilde[u] = tanhf(sum);
            }
            // h = (1-z)*h_prev + z*h_tilde
            for (int u = 0; u < H; u++) {
                h[u] = (1.0f - z[u]) * h_prev[u] + z[u] * h_tilde[u];
            }
            // swap h_prev and h
            float *tmp = h_prev; h_prev = h; h = tmp;
        }
        // final h is in h_prev
        // logits = h_prev * Wy + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int u = 0; u < H; u++) sum += h_prev[u] * Wy[u * C + c];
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