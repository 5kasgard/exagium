```hypothesis
Family: label-gru (GRU with embeddings). Character-level language modeling benefits from sequential processing; a small GRU captures n-gram statistics and longer dependencies better than fixed-window MLPs. With 16-byte context, a GRU (D=32, H=64) has ~31k params, trains fast on 24k examples, and infers in ~16*O(H^2) ops. If dev accuracy ≤ 0.5157 (label-kn) or instructions/item > 50k, the approach fails.
```

```python
"""label-gru: GRU with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Architecture: embed(256->32) -> GRU(32->64) -> linear(64->65).
Train: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Export: magic=0x47525531, d=16, D=32, H=64, C=65; then float32 arrays in order:
 embed[256*D], W[D*3H], U[H*3H], b[3H], W_out[H*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D, H = 32, 64  # embedding dim, hidden size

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    # init
    embed = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W = (rng.uniform(-1, 1, (D, 3*H)) * math.sqrt(6.0 / D)).astype(np.float32)
    U = (rng.uniform(-1, 1, (H, 3*H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b = np.zeros(3*H, np.float32)
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [embed, W, U, b, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward_batch(x_batch):
        """x_batch: (B, 16) uint8. Returns logits (B, C), and cache for backward."""
        B = x_batch.shape[0]
        h = np.zeros((B, H), np.float32)
        # cache per timestep: x_emb, gates, z, r, h_tilde, h_prev
        cache = []
        for t in range(16):
            x_emb = embed[x_batch[:, t]]  # (B, D)
            gates = x_emb @ W + h @ U + b  # (B, 3H)
            z = sigmoid(gates[:, :H])
            r = sigmoid(gates[:, H:2*H])
            h_tilde = np.tanh(gates[:, 2*H:])
            h_new = (1 - z) * h + z * h_tilde
            cache.append((x_emb, gates, z, r, h_tilde, h.copy()))
            h = h_new
        logits = h @ W_out + b_out
        return logits, cache

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return (probs / B).astype(np.float32)  # dL/dlogits

    def backward_batch(dlogits, cache, y_batch):
        B = dlogits.shape[0]
        grads = [np.zeros_like(p) for p in params]
        # output layer
        h_final = cache[-1][5]  # h after last step? wait, cache stores h_prev before update
        # Actually cache[t][5] is h before update at step t. We need h after step 15.
        # Let's recompute h_final from cache: it's the h after last update.
        # We stored h_prev in cache, but we can get h_final from the last h_new.
        # We'll store h_final separately.
        # For simplicity, we'll recompute h_final in forward and return it.
        pass  # We'll restructure forward to return h_final.

    # Rewriting forward to return h_final and cache with h_prev.
    def forward_batch(x_batch):
        B = x_batch.shape[0]
        h = np.zeros((B, H), np.float32)
        cache = []
        for t in range(16):
            x_emb = embed[x_batch[:, t]]
            gates = x_emb @ W + h @ U + b
            z = sigmoid(gates[:, :H])
            r = sigmoid(gates[:, H:2*H])
            h_tilde = np.tanh(gates[:, 2*H:])
            cache.append((x_emb, gates, z, r, h_tilde, h.copy()))
            h = (1 - z) * h + z * h_tilde
        logits = h @ W_out + b_out
        return logits, cache, h

    def backward_batch(dlogits, cache, h_final):
        B = dlogits.shape[0]
        grads = [np.zeros_like(p) for p in params]
        # grads indices: 0 embed, 1 W, 2 U, 3 b, 4 W_out, 5 b_out
        grads[4] = h_final.T @ dlogits
        grads[5] = dlogits.sum(axis=0)
        dh = dlogits @ W_out.T  # (B, H)

        # backprop through time
        for t in reversed(range(16)):
            x_emb, gates, z, r, h_tilde, h_prev = cache[t]
            # h = (1-z)*h_prev + z*h_tilde
            dh_tilde = dh * z
            dz = dh * (h_tilde - h_prev)
            # gates: [z, r, h_tilde]
            dgates = np.zeros((B, 3*H), np.float32)
            dgates[:, :H] = dz * dsigmoid(z)
            dgates[:, H:2*H] = 0  # will add from h_tilde path
            dgates[:, 2*H:] = dh_tilde * dtanh(h_tilde)
            # r contributes to h_tilde: h_tilde = tanh(xW_h + (r*h_prev)U_h + b_h)
            # So we need to split dgates for h_tilde part to r and h_prev.
            # Let's denote the three gate outputs: z_g, r_g, h_g.
            # We have dL/dh_g = dgates[:, 2*H:]
            # h_g = tanh( xW_h + (r_g * h_prev) U_h + b_h )
            # So dL/dr_g = (dL/dh_g * dtanh) @ U_h^T * h_prev
            # dL/dh_prev from this path = (dL/dh_g * dtanh) @ U_h^T * r_g
            # Also dL/dx_emb from h_g, etc.
            # We'll split W, U, b into three parts.
            W_z, W_r, W_h = W[:, :H], W[:, H:2*H], W[:, 2*H:]
            U_z, U_r, U_h = U[:, :H], U[:, H:2*H], U[:, 2*H:]
            b_z, b_r, b_h = b[:H], b[H:2*H], b[2*H:]

            dh_g = dgates[:, 2*H:] * dtanh(h_tilde)  # (B, H)
            # gradients for h_g branch
            grads[1][:, 2*H:] += x_emb.T @ dh_g
            grads[2][:, 2*H:] += (r * h_prev).T @ dh_g
            grads[3][2*H:] += dh_g.sum(axis=0)
            dr = (dh_g @ U_h.T) * h_prev  # (B, H)
            dh_prev_from_h = (dh_g @ U_h.T) * r  # (B, H)

            # gradients for z branch
            dz_g = dgates[:, :H] * dsigmoid(z)
            grads[1][:, :H] += x_emb.T @ dz_g
            grads[2][:, :H] += h_prev.T @ dz_g
            grads[3][:H] += dz_g.sum(axis=0)
            dh_prev_from_z = dz_g @ U_z.T

            # gradients for r branch
            dr_g = dr * dsigmoid(r)
            grads[1][:, H:2*H] += x_emb.T @ dr_g
            grads[2][:, H:2*H] += h_prev.T @ dr_g
            grads[3][H:2*H] += dr_g.sum(axis=0)
            dh_prev_from_r = dr_g @ U_r.T

            # total dh_prev
            dh = dh_prev_from_h + dh_prev_from_z + dh_prev_from_r

            # embedding gradients
            dx_emb = (dgates[:, :H] @ U_z.T + dgates[:, H:2*H] @ U_r.T + dgates[:, 2*H:] @ U_h.T)  # wait, that's wrong.
            # Actually dx_emb = dgates @ W^T
            dx_emb = dgates @ W.T
            # accumulate embedding grads
            np.add.at(grads[0], x_batch[:, t], dx_emb)

        # L2 regularization gradients
        for i, p in enumerate(params):
            grads[i] += L2 * p
        return grads

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch, y_batch = X[idx], y[idx]
            logits, cache, h_final = forward_batch(x_batch)
            dlogits = loss_grad(logits, y_batch)
            grads = backward_batch(dlogits, cache, h_final)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x47525531, d, D, H, C)
    out += embed.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic=0x47525531, d=16, D=32, H=64, C=65 (all int32).
 * Then float32 arrays: embed[256*D], W[D*3H], U[H*3H], b[3H], W_out[H*C], b_out[C]. */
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
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (256L*D + D*3L*H + H*3L*H + 3L*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W = embed + 256L * D;
    const float *U = W + D * 3L * H;
    const float *b = U + H * 3L * H;
    const float *W_out = b + 3L * H;
    const float *b_out = W_out + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *gates = malloc(3L * H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * D;
            memcpy(x_emb, e, D * sizeof(float));
            // gates = x_emb @ W + h @ U + b
            for (int j = 0; j < 3*H; j++) {
                float sum = b[j];
                for (int k2 = 0; k2 < D; k2++) sum += x_emb[k2] * W[k2 * 3L * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U[k2 * 3L * H + j];
                gates[j] = sum;
            }
            for (int j = 0; j < H; j++) {
                z[j] = sigmoid(gates[j]);
                r[j] = sigmoid(gates[H + j]);
                h_tilde[j] = tanh_f(gates[2*H + j]);
            }
            for (int j = 0; j < H; j++) {
                h[j] = (1 - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```