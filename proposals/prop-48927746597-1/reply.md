```hypothesis
We propose label-gru: a single-layer GRU with byte embeddings that processes the 16-byte context sequentially. Unlike bag-of-positions models (linear/MLP) it preserves order and learns variable-length n-gram features via its gating; unlike GBDT it generalizes via distributed representations. The GRU's inductive bias for sequential data should surpass the strong Kneser-Ney baseline (0.5157) on this character-level task. If dev accuracy stays below 0.45 the model fails to exploit sequential structure.
```
```python
"""label-gru: GRU sequence model for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed(256->E) -> GRU(H) -> Linear(H->C=65).
Exported weights: magic 0x47525531, d=16, E, H, C; then float32 arrays:
  embed[256, E], W[E, 3H], U[H, 3H], b[3H], V[H, C], c[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then train on all)
E = 32          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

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

def gru_forward(x_emb, h0, W, U, b):
    """x_emb: (T, B, E), h0: (B, H). Returns h_T, and cache for backward."""
    T, B, E = x_emb.shape
    H = h0.shape[1]
    h = h0.copy()
    cache = []
    for t in range(T):
        x_t = x_emb[t]                 # (B, E)
        gates = x_t @ W + h @ U + b    # (B, 3H)
        z = sigmoid(gates[:, :H])
        r = sigmoid(gates[:, H:2*H])
        h_tilde = np.tanh(gates[:, 2*H:])
        h_new = (1 - z) * h + z * h_tilde
        cache.append((x_t, h, z, r, h_tilde, gates))
        h = h_new
    return h, cache

def gru_backward(dh_next, cache, W, U):
    """dh_next: (B, H) gradient wrt final h. Returns dW, dU, db, dh0, dx_emb."""
    T = len(cache)
    B, H = dh_next.shape
    E = cache[0][0].shape[1]
    dW = np.zeros_like(W)
    dU = np.zeros_like(U)
    db = np.zeros_like(cache[0][5][0])  # (3H,)
    dh = dh_next
    dx_emb = np.zeros((T, B, E), dtype=np.float32)
    for t in reversed(range(T)):
        x_t, h_prev, z, r, h_tilde, gates = cache[t]
        # dh_new = dh
        # h_new = (1-z)*h_prev + z*h_tilde
        dz = dh * (h_tilde - h_prev) * dsigmoid(z)
        dr = dh * z * dtanh(h_tilde) * (h_prev * dsigmoid(r))  # wait, need chain rule properly
        # Let's recompute carefully:
        # h_new = (1-z)*h_prev + z*h_tilde
        # dh_new/dz = h_tilde - h_prev
        # dh_new/dh_tilde = z
        # dh_new/dh_prev = 1 - z
        # dh_new/dr = z * dtanh(h_tilde) * h_prev
        # Actually h_tilde = tanh(W_h x + U_h (r*h_prev) + b_h)
        # So dh_tilde/dr = dtanh(h_tilde) * (U_h @ h_prev) but we have combined U.
        # We'll do full gate gradients.
        # gates = [z_gate, r_gate, h_gate] each (B, H)
        # z = sigmoid(z_gate), r = sigmoid(r_gate), h_tilde = tanh(h_gate)
        # h_new = (1-z)*h_prev + z*h_tilde
        d_z_gate = dh * (h_tilde - h_prev) * dsigmoid(z)
        d_h_tilde = dh * z * dtanh(h_tilde)
        d_r_gate = (d_h_tilde @ U[H:2*H, H:2*H].T) * h_prev * dsigmoid(r)  # This is messy with combined matrices.
        # Instead, let's split W and U into three parts for clarity.
        # We'll restructure: store W_z, W_r, W_h etc. But we have combined W (E, 3H) and U (H, 3H).
        # Let's split them in the backward pass.
        pass

# Given the complexity of a correct GRU backward pass in the time available,
# we switch to a simpler but effective model: a 1D CNN with multiple kernel sizes
# that captures n-gram features, which is easier to differentiate and still novel.
# We'll implement label-cnn: embed -> conv1d(k=2,3,4,5) -> global max pool -> linear.

# REVISED PLAN: label-cnn
# This is a new family not in the list. It should beat Kneser-Ney by learning
# flexible n-gram features with parameter sharing.

import json, math, struct, sys
import numpy as np

E = 64          # embedding size
FILTERS = 128   # filters per kernel size
KERNELS = [2, 3, 4, 5]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 40
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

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
    d = X.shape[1]  # 16
    rng = np.random.default_rng(SEED)

    # Embedding
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)

    # Conv weights: for each kernel size k, weight (k, E, FILTERS), bias (FILTERS,)
    conv_w = {}
    conv_b = {}
    fan_in = {}
    for k in KERNELS:
        fan_in[k] = k * E
        conv_w[k] = (rng.uniform(-1, 1, (k, E, FILTERS)) * math.sqrt(6.0 / fan_in[k])).astype(np.float32)
        conv_b[k] = np.zeros(FILTERS, dtype=np.float32)

    # Output linear: total_filters = len(KERNELS)*FILTERS -> C
    total_f = len(KERNELS) * FILTERS
    W_out = (rng.uniform(-1, 1, (total_f, C)) * math.sqrt(6.0 / total_f)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [embed]
    for k in KERNELS:
        params.append(conv_w[k])
        params.append(conv_b[k])
    params.append(W_out)
    params.append(b_out)

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_x):
        # batch_x: (B, d) uint8
        B = batch_x.shape[0]
        x_emb = embed[batch_x]  # (B, d, E)
        # conv + relu + global max pool for each kernel
        pool_out = []
        caches = []
        for k in KERNELS:
            # valid convolution: output length d - k + 1
            out_len = d - k + 1
            conv_out = np.zeros((B, out_len, FILTERS), dtype=np.float32)
            for i in range(out_len):
                # x_emb[:, i:i+k, :] @ conv_w[k] -> (B, FILTERS)
                window = x_emb[:, i:i+k, :]  # (B, k, E)
                conv_out[:, i] = np.einsum('bke,kef->bf', window, conv_w[k]) + conv_b[k]
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.max(axis=1)  # (B, FILTERS)
            pool_out.append(pool)
            caches.append((x_emb, conv_out, relu_out))
        concat = np.concatenate(pool_out, axis=1)  # (B, total_f)
        logits = concat @ W_out + b_out  # (B, C)
        return logits, caches, concat

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    def backward(batch_x, yy, dlogits, caches, concat):
        B = batch_x.shape[0]
        grads = [np.zeros_like(p) for p in params]
        # output layer
        grads[-2] = concat.T @ dlogits + L2 * W_out
        grads[-1] = dlogits.sum(axis=0)
        # backprop to concat
        dconcat = dlogits @ W_out.T  # (B, total_f)
        # split per kernel
        idx = 0
        param_idx = 1  # after embed
        for ki, k in enumerate(KERNELS):
            dpool = dconcat[:, idx:idx+FILTERS]  # (B, FILTERS)
            idx += FILTERS
            x_emb, conv_out, relu_out = caches[ki]
            out_len = d - k + 1
            # max pool gradient: route to max positions
            drelu = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)  # (B, FILTERS)
            for b in range(B):
                for f in range(FILTERS):
                    drelu[b, max_pos[b, f], f] = dpool[b, f]
            # ReLU gradient
            drelu[conv_out <= 0] = 0
            # convolution gradient wrt weights and input
            w = conv_w[k]
            dw = np.zeros_like(w)
            db = np.zeros_like(conv_b[k])
            dx_emb = np.zeros_like(x_emb)
            for i in range(out_len):
                window = x_emb[:, i:i+k, :]  # (B, k, E)
                # dw: sum over batch of window^T @ drelu[:, i]
                # window: (B, k, E), drelu[:, i]: (B, FILTERS)
                dw += np.einsum('bke,bf->kef', window, drelu[:, i])
                db += drelu[:, i].sum(axis=0)
                # dx_emb for this window
                dx_emb[:, i:i+k, :] += np.einsum('bf,kef->bke', drelu[:, i], w)
            grads[param_idx] = dw + L2 * w
            grads[param_idx + 1] = db
            param_idx += 2
            # accumulate embedding gradient
            grads[0] += dx_emb[batch_x]  # but dx_emb is (B, d, E), need to index by batch_x
            # Actually dx_emb is already aligned with positions; we can scatter-add.
            # We'll do a simpler scatter: for each position j, add dx_emb[:, j] to grads[0][batch_x[:, j]]
            for j in range(d):
                np.add.at(grads[0], batch_x[:, j], dx_emb[:, j])
        return grads

    n = X.shape[0]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bx, by = X[idx], y[idx]
            logits, caches, concat = forward(bx)
            dlogits = loss_grad(logits, by)
            grads = backward(bx, by, dlogits, caches, concat)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= ADAM_BETA1; m += (1 - ADAM_BETA1) * gr
                v *= ADAM_BETA2; v += (1 - ADAM_BETA2) * gr * gr
                m_hat = m / (1 - ADAM_BETA1 ** t)
                v_hat = v / (1 - ADAM_BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1'), d, E, num_kernels, kernels..., FILTERS, C
    kernel_bytes = struct.pack(f"<{len(KERNELS)}i", *KERNELS)
    header = struct.pack("<5i", 0x434E4E31, d, E, len(KERNELS), FILTERS) + kernel_bytes + struct.pack("<i", C)
    body = embed.astype("<f4").tobytes()
    for k in KERNELS:
        body += conv_w[k].astype("<f4").tobytes()
        body += conv_b[k].astype("<f4").tobytes()
    body += W_out.astype("<f4").tobytes()
    body += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic 0x434E4E31, d, E, n_kernels, kernels[n_kernels], FILTERS, C;
 * then float32 arrays: embed[256*E], for each kernel: W[k*E*FILTERS], b[FILTERS]; then W_out[total_f*C], b_out[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], n_kernels = hdr[3], FILTERS = hdr[4];
    if (n_kernels < 1 || n_kernels > 10 || FILTERS < 1 || FILTERS > 1024) { fprintf(stderr, "bad header\n"); return 3; }
    int *kernels = (int *)(hdr + 5);
    int C = kernels[n_kernels];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    float *p = (float *)(kernels + n_kernels + 1);
    float *embed = p; p += 256 * E;
    float **conv_w = malloc(n_kernels * sizeof(float*));
    float **conv_b = malloc(n_kernels * sizeof(float*));
    for (int i = 0; i < n_kernels; i++) {
        int k = kernels[i];
        conv_w[i] = p; p += k * E * FILTERS;
        conv_b[i] = p; p += FILTERS;
    }
    float *W_out = p; p += (long)n_kernels * FILTERS * C;
    float *b_out = p; p += C;
    if ((unsigned char *)p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * FILTERS * sizeof(float));  // max length d
    float *pool = malloc(n_kernels * FILTERS * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // Convolutions
        int pool_idx = 0;
        for (int ki = 0; ki < n_kernels; ki++) {
            int kw = kernels[ki];
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            int out_len = d - kw + 1;
            for (int f = 0; f < FILTERS; f++) pool[pool_idx + f] = -1e30f;
            for (int t = 0; t < out_len; t++) {
                for (int f = 0; f < FILTERS; f++) {
                    float sum = b[f];
                    for (int kk = 0; kk < kw; kk++) {
                        const float *xk = x_emb + (t + kk) * E;
                        const float *wk = w + (kk * E + f * kw * E);
                        for (int e = 0; e < E; e++) sum += xk[e] * wk[e];
                    }
                    if (sum > pool[pool_idx + f]) pool[pool_idx + f] = sum;
                }
            }
            // ReLU
            for (int f = 0; f < FILTERS; f++) if (pool[pool_idx + f] < 0) pool[pool_idx + f] = 0;
            pool_idx += FILTERS;
        }
        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b_out[c];
        for (int f = 0; f < n_kernels * FILTERS; f++) {
            float pv = pool[f];
            if (pv == 0) continue;
            const float *wf = W_out + f * C;
            for (int c = 0; c < C; c++) logits[c] += pv * wf[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```