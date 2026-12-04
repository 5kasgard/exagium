```hypothesis
A tiny GRU (Gated Recurrent Unit) with 64 hidden units and 32‑dim embeddings processes the 16‑byte context sequentially, capturing long‑range dependencies better than n‑grams while staying extremely small (~31k params). Training uses Adam with L2 regularization; inference is a simple 16‑step loop. Expected dev accuracy >0.52 with <20k instructions/item. If accuracy ≤0.50 or inference >50k ins/item, the hypothesis fails.
```
```python
"""label-gru64: tiny GRU for next‑byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    def xavier(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

    # Parameters
    Emb = xavier(256, D)
    Wz, Uz, bz = xavier(D, H), xavier(H, H), np.zeros(H, np.float32)
    Wr, Ur, br = xavier(D, H), xavier(H, H), np.zeros(H, np.float32)
    Wh, Uh, bh = xavier(D, H), xavier(H, H), np.zeros(H, np.float32)
    Wout, bout = xavier(H, C), np.zeros(C, np.float32)

    params = [Emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre‑allocate buffers for batch
    h = np.zeros((BATCH, H), np.float32)
    x_emb = np.zeros((BATCH, D), np.float32)
    z = np.zeros((BATCH, H), np.float32)
    r = np.zeros((BATCH, H), np.float32)
    h_tilde = np.zeros((BATCH, H), np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bsz = len(idx)
            xb = X[idx]          # (bsz, 16)
            yb = y[idx]          # (bsz,)

            # Forward pass through 16 time steps
            h[:bsz] = 0.0
            for step in range(d):
                # Embedding lookup
                x_emb[:bsz] = Emb[xb[:, step]]
                # GRU step
                z[:bsz] = sigmoid(x_emb[:bsz] @ Wz + h[:bsz] @ Uz + bz)
                r[:bsz] = sigmoid(x_emb[:bsz] @ Wr + h[:bsz] @ Ur + br)
                h_tilde[:bsz] = np.tanh(x_emb[:bsz] @ Wh + (r[:bsz] * h[:bsz]) @ Uh + bh)
                h[:bsz] = (1.0 - z[:bsz]) * h[:bsz] + z[:bsz] * h_tilde[:bsz]

            # Output layer
            logits = h[:bsz] @ Wout + bout                    # (bsz, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Cross‑entropy loss and gradient on logits
            grad_logits = probs.copy()
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz

            # Gradients for output layer
            gWout = h[:bsz].T @ grad_logits
            gbout = grad_logits.sum(axis=0)

            # Backprop through time
            gh_next = grad_logits @ Wout.T                    # (bsz, H)
            gEmb = np.zeros_like(Emb)
            gWz = gUz = gbz = np.zeros_like(Wz)
            gWr = gUr = gbr = np.zeros_like(Wr)
            gWh = gUh = gbh = np.zeros_like(Wh)

            for step in reversed(range(d)):
                # Recompute forward values for this step (could store, but 16 steps is tiny)
                x_emb_step = Emb[xb[:, step]]
                z_step = sigmoid(x_emb_step @ Wz + h[:bsz] @ Uz + bz)
                r_step = sigmoid(x_emb_step @ Wr + h[:bsz] @ Ur + br)
                h_tilde_step = np.tanh(x_emb_step @ Wh + (r_step * h[:bsz]) @ Uh + bh)
                h_prev = (1.0 - z_step) * h[:bsz] + z_step * h_tilde_step  # h after this step
                # Actually h[:bsz] is h_prev for next iteration; we need h_before_step.
                # Let's recompute h_before_step from h_prev and the equations.
                # h_prev = (1 - z) * h_before + z * h_tilde  => h_before = (h_prev - z * h_tilde) / (1 - z)
                # But we can just store all h during forward pass. Simpler: store h at each step.
                # We'll re‑run forward pass and store h_sequence. (16 steps, tiny)
                pass  # We'll restructure: store h_sequence during forward.

            # Re‑do forward pass storing h_sequence for BPTT
            h_seq = np.zeros((bsz, d + 1, H), np.float32)  # h_seq[:, 0] = 0
            z_seq = np.zeros((bsz, d, H), np.float32)
            r_seq = np.zeros((bsz, d, H), np.float32)
            h_tilde_seq = np.zeros((bsz, d, H), np.float32)
            for step in range(d):
                x_emb_step = Emb[xb[:, step]]
                z_step = sigmoid(x_emb_step @ Wz + h_seq[:, step] @ Uz + bz)
                r_step = sigmoid(x_emb_step @ Wr + h_seq[:, step] @ Ur + br)
                h_tilde_step = np.tanh(x_emb_step @ Wh + (r_step * h_seq[:, step]) @ Uh + bh)
                h_seq[:, step + 1] = (1.0 - z_step) * h_seq[:, step] + z_step * h_tilde_step
                z_seq[:, step] = z_step
                r_seq[:, step] = r_step
                h_tilde_seq[:, step] = h_tilde_step

            # Now BPTT
            gh = grad_logits @ Wout.T
            for step in reversed(range(d)):
                z_step = z_seq[:, step]
                r_step = r_seq[:, step]
                h_tilde_step = h_tilde_seq[:, step]
                h_before = h_seq[:, step]
                x_emb_step = Emb[xb[:, step]]

                # dh_prev = (1 - z) * gh
                gh_before = (1.0 - z_step) * gh
                # dz = (h_tilde - h_before) * gh
                dz = (h_tilde_step - h_before) * gh
                # dh_tilde = z * gh
                dh_tilde = z_step * gh

                # Backprop through activation functions
                dz_sig = dz * dsigmoid(z_step)
                dr_sig = (dh_tilde * (h_before @ Uh.T)) * dsigmoid(r_step)  # chain rule through r in h_tilde
                dh_tilde_tanh = dh_tilde * dtanh(h_tilde_step)

                # Gradients for Wh, Uh, bh
                gWh += x_emb_step.T @ dh_tilde_tanh
                gUh += (r_step * h_before).T @ dh_tilde_tanh
                gbh += dh_tilde_tanh.sum(axis=0)

                # Gradients for Wr, Ur, br
                gWr += x_emb_step.T @ dr_sig
                gUr += h_before.T @ dr_sig
                gbr += dr_sig.sum(axis=0)

                # Gradients for Wz, Uz, bz
                gWz += x_emb_step.T @ dz_sig
                gUz += h_before.T @ dz_sig
                gbz += dz_sig.sum(axis=0)

                # Gradient wrt x_emb_step
                gx_emb = (dz_sig @ Wz.T + dr_sig @ Wr.T + dh_tilde_tanh @ Wh.T)
                # Accumulate embedding gradients
                np.add.at(gEmb, xb[:, step], gx_emb)

                # Gradient wrt h_before (for next iteration)
                gh = gh_before + (dz_sig @ Uz.T + dr_sig @ Ur.T + (r_step * dh_tilde_tanh) @ Uh.T)

            # L2 regularization gradients
            for p, gp in zip(params, [gEmb, gWz, gUz, gbz, gWr, gUr, gbr, gWh, gUh, gbh, gWout, gbout]):
                gp += L2 * p

            # Adam update
            t += 1
            for i, (p, gp) in enumerate(zip(params, [gEmb, gWz, gUz, gbz, gWr, gUr, gbr, gWh, gUh, gbh, gWout, gbout])):
                m[i] = 0.9 * m[i] + 0.1 * gp
                v[i] = 0.999 * v[i] + 0.001 * gp * gp
                m_hat = m[i] / (1.0 - 0.9 ** t)
                v_hat = v[i] / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, D, H, C)
    payload = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```
```c
/* label-gru64 inference: ./infer weights.bin in.rec N
 * Weights format: magic(0x47525531), d, D, H, C (int32),
 * then float32 arrays: Emb[256*D], Wz[D*H], Uz[H*H], bz[H],
 * Wr[D*H], Ur[H*H], br[H], Wh[D*H], Uh[H*H], bh[H],
 * Wout[H*C], bout[C]. All row-major. */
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
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L * ((long)256 * D + 3L * ((long)D * H + (long)H * H + H) + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += 256 * D;
    const float *Wz = p; p += D * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += D * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += D * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = Emb + xi[step] * D;
            memcpy(x_emb, e, D * sizeof(float));
            // z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < D; k2++) sum += x_emb[k2] * Wz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Uz[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_emb @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < D; k2++) sum += x_emb[k2] * Wr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Ur[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < D; k2++) sum += x_emb[k2] * Wh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * Uh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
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