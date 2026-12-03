```hypothesis
A small GRU with byte embeddings (label-gru) can model sequential dependencies in the 16‑byte context more effectively than fixed‑order n‑grams. The GRU's gating allows it to learn variable‑length patterns and should surpass the interpolated Kneser‑Ney baseline (0.5157) on this character‑level task. If dev accuracy ≤ 0.51, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 64          # embedding dimension
H = 128         # GRU hidden size
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 20
L2 = 1e-5
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0..64
    N = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # GRU weights: [W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n]
    # Shapes: (H, E), (H, H), (H,), ...
    scale = lambda fan_in, fan_out: math.sqrt(6.0 / (fan_in + fan_out))
    W_ir = (rng.uniform(-1, 1, (H, E)) * scale(E, H)).astype(np.float32)
    W_hr = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    b_r  = np.zeros(H, np.float32)
    W_iz = (rng.uniform(-1, 1, (H, E)) * scale(E, H)).astype(np.float32)
    W_hz = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    b_z  = np.zeros(H, np.float32)
    W_in = (rng.uniform(-1, 1, (H, E)) * scale(E, H)).astype(np.float32)
    W_hn = (rng.uniform(-1, 1, (H, H)) * scale(H, H)).astype(np.float32)
    b_n  = np.zeros(H, np.float32)
    W_out = (rng.uniform(-1, 1, (C, H)) * scale(H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward pass
            # Embedding lookup
            x_emb = emb[xb]            # (B, 16, E)
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backprop
            hs = [h.copy()]
            rs, zs, ns = [], [], []
            for step in range(d):
                x = x_emb[:, step, :]  # (B, E)
                r = sigmoid(x @ W_ir.T + h @ W_hr.T + b_r)
                z = sigmoid(x @ W_iz.T + h @ W_hz.T + b_z)
                n = np.tanh(x @ W_in.T + (r * h) @ W_hn.T + b_n)
                h_new = (1 - z) * n + z * h
                rs.append(r); zs.append(z); ns.append(n)
                hs.append(h_new.copy())
                h = h_new
            h_final = h                # (B, H)

            # Output logits
            logits = h_final @ W_out.T + b_out   # (B, C)
            probs = softmax(logits.astype(np.float64)).astype(np.float32)

            # Loss gradient (cross-entropy)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backprop output layer
            dW_out = dlogits.T @ h_final
            db_out = dlogits.sum(axis=0)
            dh_next = dlogits @ W_out

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            grads[-2] = dW_out.astype(np.float32)
            grads[-1] = db_out.astype(np.float32)

            # Backprop through time
            d_emb = np.zeros_like(emb)
            for step in reversed(range(d)):
                h_prev = hs[step]
                h_new = hs[step+1]
                r = rs[step]; z = zs[step]; n = ns[step]
                x = x_emb[:, step, :]
                x_idx = xb[:, step]

                dh_new = dh_next

                # h_new = (1-z)*n + z*h_prev
                dz = dh_new * (h_prev - n)
                dn = dh_new * (1 - z)
                dh_prev = dh_new * z

                # n = tanh( x@W_in.T + (r*h_prev)@W_hn.T + b_n )
                dn_raw = dn * (1 - n**2)
                grads[7] += (dn_raw.T @ x).astype(np.float32)          # W_in
                grads[9] += dn_raw.sum(axis=0).astype(np.float32)      # b_n
                grads[8] += (dn_raw.T @ (r * h_prev)).astype(np.float32) # W_hn
                d_rh = dn_raw @ W_hn

                # r*h_prev
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                # r = sigmoid( x@W_ir.T + h_prev@W_hr.T + b_r )
                dr_raw = dr * r * (1 - r)
                grads[1] += (dr_raw.T @ x).astype(np.float32)          # W_ir
                grads[2] += (dr_raw.T @ h_prev).astype(np.float32)     # W_hr
                grads[3] += dr_raw.sum(axis=0).astype(np.float32)      # b_r
                dh_prev += dr_raw @ W_hr
                dx = dr_raw @ W_ir

                # z = sigmoid( x@W_iz.T + h_prev@W_hz.T + b_z )
                dz_raw = dz * z * (1 - z)
                grads[4] += (dz_raw.T @ x).astype(np.float32)          # W_iz
                grads[5] += (dz_raw.T @ h_prev).astype(np.float32)     # W_hz
                grads[6] += dz_raw.sum(axis=0).astype(np.float32)      # b_z
                dh_prev += dz_raw @ W_hz
                dx += dz_raw @ W_iz

                # Accumulate embedding gradient
                np.add.at(d_emb, x_idx, dx.astype(np.float32))

                dh_next = dh_prev

            grads[0] = d_emb

            # L2 regularization
            for i, p in enumerate(params):
                if p.ndim == 2:  # weight matrices
                    grads[i] += L2 * p

            # Gradient clipping
            total_norm = math.sqrt(sum((g**2).sum() for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights for infer.c
    # Magic: 0x47525531 ('GRU1'), d, E, H, C
    header = struct.pack("<5i", 0x47525531, d, E, H, C)
    # Order: emb, W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out
    body = b""
    for p in params:
        body += p.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected weight size
    size_t expected = 20 +
        256 * E * 4 +
        3 * (H * E + H * H + H) * 4 +
        C * H * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wdata + 20);
    const float *emb = p; p += 256 * E;
    const float *W_ir = p; p += H * E;
    const float *W_hr = p; p += H * H;
    const float *b_r  = p; p += H;
    const float *W_iz = p; p += H * E;
    const float *W_hz = p; p += H * H;
    const float *b_z  = p; p += H;
    const float *W_in = p; p += H * E;
    const float *W_hn = p; p += H * H;
    const float *b_n  = p; p += H;
    const float *W_out = p; p += C * H;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *x_emb = emb + byte * E;

            // r = sigmoid(x_emb @ W_ir.T + h @ W_hr.T + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_ir[j * E + e];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hr[j * H + hh];
                r[j] = sigmoid_f(sum);
            }
            // z = sigmoid(x_emb @ W_iz.T + h @ W_hz.T + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_iz[j * E + e];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hz[j * H + hh];
                z[j] = sigmoid_f(sum);
            }
            // n = tanh(x_emb @ W_in.T + (r*h) @ W_hn.T + b_n)
            for (int j = 0; j < H; j++) tmp[j] = r[j] * h[j];
            for (int j = 0; j < H; j++) {
                float sum = b_n[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_in[j * E + e];
                for (int hh = 0; hh < H; hh++) sum += tmp[hh] * W_hn[j * H + hh];
                n[j] = tanhf(sum);
            }
            // h_new = (1-z)*n + z*h
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * n[j] + z[j] * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[c * H + j];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```