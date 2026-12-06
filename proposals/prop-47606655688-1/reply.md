```hypothesis
We propose a new family "label-gru": a small Gated Recurrent Unit network that processes the 16‑byte context sequentially. Unlike fixed‑order n‑grams, the GRU learns distributed character representations and can model long‑range dependencies within the context. With embedding dim 32 and hidden size 64 (~31k parameters) it is compact and fast. We expect it to exceed label‑kn’s 0.5157 dev accuracy because the recurrent architecture captures sequential structure in TinyShakespeare more effectively. If dev accuracy stays below 0.50, the hypothesis fails.
```

```python
"""GRU family for next‑character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: token embedding (256 x E) -> GRU (E, H) -> linear (H, C).
Exported as float32: magic 0x47525531, d, E, H, C; token_emb[256*E];
W_ir, W_hr, b_r; W_iz, W_hz, b_z; W_in, W_hn, b_n; W_out, b_out."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # same as label-linear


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
    token_emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)

    def init_w(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

    W_ir = init_w(E, H); W_hr = init_w(H, H); b_r = np.zeros(H, np.float32)
    W_iz = init_w(E, H); W_hz = init_w(H, H); b_z = np.zeros(H, np.float32)
    W_in = init_w(E, H); W_hn = init_w(H, H); b_n = np.zeros(H, np.float32)
    W_out = init_w(H, C); b_out = np.zeros(C, np.float32)

    params = [token_emb, W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass through GRU
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backprop
            e_seq = token_emb[xb]                 # (B, d, E)
            r_seq = np.zeros((B, d, H), np.float32)
            z_seq = np.zeros((B, d, H), np.float32)
            n_seq = np.zeros((B, d, H), np.float32)
            h_seq = np.zeros((B, d, H), np.float32)
            h_prev_seq = np.zeros((B, d, H), np.float32)

            for step in range(d):
                e = e_seq[:, step, :]             # (B, E)
                h_prev = h
                h_prev_seq[:, step, :] = h_prev
                r = sigmoid(e @ W_ir + h_prev @ W_hr + b_r)
                z = sigmoid(e @ W_iz + h_prev @ W_hz + b_z)
                n_t = np.tanh(e @ W_in + (r * h_prev) @ W_hn + b_n)
                h = (1.0 - z) * n_t + z * h_prev
                r_seq[:, step, :] = r
                z_seq[:, step, :] = z
                n_seq[:, step, :] = n_t
                h_seq[:, step, :] = h

            # Output logits
            logits = h @ W_out + b_out            # (B, C)
            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                    # (B, C)

            # Gradients for output layer
            gW_out = h.T @ dlogits                # (H, C)
            gb_out = dlogits.sum(axis=0)           # (C,)

            # Backprop through time
            dh_next = dlogits @ W_out.T            # (B, H)
            # Accumulators for GRU parameters
            gW_ir = np.zeros_like(W_ir); gW_hr = np.zeros_like(W_hr); gb_r = np.zeros_like(b_r)
            gW_iz = np.zeros_like(W_iz); gW_hz = np.zeros_like(W_hz); gb_z = np.zeros_like(b_z)
            gW_in = np.zeros_like(W_in); gW_hn = np.zeros_like(W_hn); gb_n = np.zeros_like(b_n)
            g_token_emb = np.zeros_like(token_emb)

            for step in reversed(range(d)):
                e = e_seq[:, step, :]
                h_prev = h_prev_seq[:, step, :]
                r = r_seq[:, step, :]
                z = z_seq[:, step, :]
                n_t = n_seq[:, step, :]
                h_cur = h_seq[:, step, :]

                # dh_cur = dh_next (from above) + gradient from next step? Actually dh_next already includes contribution from next step.
                # We have dh_cur = dh_next (since h_cur is used in next step as h_prev)
                dh = dh_next

                # h = (1-z)*n + z*h_prev
                dn = dh * (1.0 - z)
                dz = dh * (h_prev - n_t)
                dh_prev = dh * z

                # n = tanh(e@W_in + (r*h_prev)@W_hn + b_n)
                dn_tanh = dn * (1.0 - n_t * n_t)   # (B, H)
                gW_in += e.T @ dn_tanh
                gb_n += dn_tanh.sum(axis=0)
                de_in = dn_tanh @ W_in.T
                d_rh = dn_tanh @ W_hn.T            # (B, H)
                # d_rh is gradient w.r.t (r * h_prev)
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                # z = sigmoid(e@W_iz + h_prev@W_hz + b_z)
                dz_sig = dz * z * (1.0 - z)
                gW_iz += e.T @ dz_sig
                gW_hz += h_prev.T @ dz_sig
                gb_z += dz_sig.sum(axis=0)
                de_iz = dz_sig @ W_iz.T
                dh_prev += dz_sig @ W_hz.T

                # r = sigmoid(e@W_ir + h_prev@W_hr + b_r)
                dr_sig = dr * r * (1.0 - r)
                gW_ir += e.T @ dr_sig
                gW_hr += h_prev.T @ dr_sig
                gb_r += dr_sig.sum(axis=0)
                de_ir = dr_sig @ W_ir.T
                dh_prev += dr_sig @ W_hr.T

                # Gradient w.r.t embedding for this step
                de = de_in + de_iz + de_ir
                # Accumulate into token_emb gradient
                # xb[:, step] are the token indices for this step
                np.add.at(g_token_emb, xb[:, step], de)

                dh_next = dh_prev

            # Add L2 regularization gradients
            for p, gp in zip(params, [g_token_emb, gW_ir, gW_hr, gb_r, gW_iz, gW_hz, gb_z, gW_in, gW_hn, gb_n, gW_out, gb_out]):
                gp += L2 * p

            # Adam update
            t += 1
            grads = [g_token_emb, gW_ir, gW_hr, gb_r, gW_iz, gW_hz, gb_z, gW_in, gW_hn, gb_n, gW_out, gb_out]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += token_emb.astype("<f4").tobytes()
    out += W_ir.astype("<f4").tobytes() + W_hr.astype("<f4").tobytes() + b_r.astype("<f4").tobytes()
    out += W_iz.astype("<f4").tobytes() + W_hz.astype("<f4").tobytes() + b_z.astype("<f4").tobytes()
    out += W_in.astype("<f4").tobytes() + W_hn.astype("<f4").tobytes() + b_n.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* GRU family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=16); output is one byte (class index 0..C-1).
 * Weights format: int32 magic(0x47525531), d, E, H, C;
 * float32 token_emb[256*E];
 * float32 W_ir[E*H], W_hr[H*H], b_r[H];
 * float32 W_iz[E*H], W_hz[H*H], b_z[H];
 * float32 W_in[E*H], W_hn[H*H], b_n[H];
 * float32 W_out[H*C], b_out[C]. */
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
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + 256L * E
        + 3L * E * H + 3L * H * H + 3L * H
        + H * C + C;
    if (nw != 20 + (long)expected * 4) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, 20+expected*4); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *token_emb = p; p += 256 * E;
    const float *W_ir = p; p += E * H;
    const float *W_hr = p; p += H * H;
    const float *b_r  = p; p += H;
    const float *W_iz = p; p += E * H;
    const float *W_hz = p; p += H * H;
    const float *b_z  = p; p += H;
    const float *W_in = p; p += E * H;
    const float *W_hn = p; p += H * H;
    const float *b_n  = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n_gate = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc((E > H ? E : H) * sizeof(float));  // reusable buffer

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            const float *e = token_emb + xi[step] * E;

            // r = sigmoid(e*W_ir + h*W_hr + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_ir[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hr[k * H + j];
                r[j] = sigmoid(sum);
            }

            // z = sigmoid(e*W_iz + h*W_hz + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_iz[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hz[k * H + j];
                z[j] = sigmoid(sum);
            }

            // n = tanh(e*W_in + (r*h)*W_hn + b_n)
            for (int j = 0; j < H; j++) {
                float sum = b_n[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_in[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * W_hn[k * H + j];
                n_gate[j] = tanhf(sum);
            }

            // h = (1-z)*n + z*h
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * n_gate[j] + z[j] * h[j];
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(r); free(z); free(n_gate); free(logits); free(tmp);
    return 0;
}
```