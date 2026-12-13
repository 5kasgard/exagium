```hypothesis
We propose label-gru: a small GRU that reads the 16-byte context sequentially with learned embeddings (dim 32) and a 64-unit hidden state, then predicts the next character with a linear layer. Character-level language modeling benefits from sequential processing and learned representations that generalize better than fixed n-gram statistics. If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
EMBED_DIM = 32
HIDDEN_DIM = 64
VOCAB_SIZE = 65
CONTEXT_LEN = 16
BATCH_SIZE = 128
EPOCHS = 30
LR = 1e-3
L2 = 1e-5
SEED = 1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x47525531  # "GRU1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x, h0, params):
    """x: (B, T, E), h0: (B, H). Returns h_seq (B, T, H) and cache for backward."""
    W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n = params[:9]
    B, T, E = x.shape
    H = HIDDEN_DIM
    h = h0.copy()
    h_seq = np.zeros((B, T, H), dtype=np.float32)
    # Cache for backward
    cache = {
        'x': x, 'h_prev': np.zeros((B, T, H), dtype=np.float32),
        'r': np.zeros((B, T, H), dtype=np.float32),
        'z': np.zeros((B, T, H), dtype=np.float32),
        'n': np.zeros((B, T, H), dtype=np.float32),
        'h': np.zeros((B, T, H), dtype=np.float32)
    }
    for t in range(T):
        xt = x[:, t, :]  # (B, E)
        cache['h_prev'][:, t, :] = h
        r = sigmoid(xt @ W_ir + h @ W_hr + b_r)
        z = sigmoid(xt @ W_iz + h @ W_hz + b_z)
        n = np.tanh(xt @ W_in + (r * h) @ W_hn + b_n)
        h = (1 - z) * n + z * h
        cache['r'][:, t, :] = r
        cache['z'][:, t, :] = z
        cache['n'][:, t, :] = n
        cache['h'][:, t, :] = h
        h_seq[:, t, :] = h
    return h_seq, cache

def gru_backward(dh_next, cache, params):
    """dh_next: (B, H) gradient wrt final hidden state. Returns gradients for params and dx."""
    W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n = params[:9]
    x = cache['x']
    h_prev = cache['h_prev']
    r = cache['r']
    z = cache['z']
    n = cache['n']
    h = cache['h']
    B, T, E = x.shape
    H = HIDDEN_DIM
    # Initialize gradients
    dW_ir = np.zeros_like(W_ir)
    dW_hr = np.zeros_like(W_hr)
    db_r = np.zeros_like(b_r)
    dW_iz = np.zeros_like(W_iz)
    dW_hz = np.zeros_like(W_hz)
    db_z = np.zeros_like(b_z)
    dW_in = np.zeros_like(W_in)
    dW_hn = np.zeros_like(W_hn)
    db_n = np.zeros_like(b_n)
    dx = np.zeros_like(x)
    dh = dh_next.copy()
    for t in reversed(range(T)):
        xt = x[:, t, :]
        h_prev_t = h_prev[:, t, :]
        r_t = r[:, t, :]
        z_t = z[:, t, :]
        n_t = n[:, t, :]
        h_t = h[:, t, :]
        # dh_t = dh (from next step) + gradient from output if t==T-1 (handled outside)
        # h_t = (1 - z_t) * n_t + z_t * h_prev_t
        dn_t = dh * (1 - z_t)
        dz_t = dh * (h_prev_t - n_t)
        dh_prev_t = dh * z_t
        # n_t = tanh(xt @ W_in + (r_t * h_prev_t) @ W_hn + b_n)
        dn_pre = dn_t * (1 - n_t ** 2)
        dW_in += xt.T @ dn_pre
        db_n += dn_pre.sum(axis=0)
        dx[:, t, :] += dn_pre @ W_in.T
        d_rh = dn_pre @ W_hn.T  # (B, H)
        dr_t = d_rh * h_prev_t
        dh_prev_t += d_rh * r_t
        # r_t = sigmoid(xt @ W_ir + h_prev_t @ W_hr + b_r)
        dr_pre = dr_t * r_t * (1 - r_t)
        dW_ir += xt.T @ dr_pre
        dW_hr += h_prev_t.T @ dr_pre
        db_r += dr_pre.sum(axis=0)
        dx[:, t, :] += dr_pre @ W_ir.T
        dh_prev_t += dr_pre @ W_hr.T
        # z_t = sigmoid(xt @ W_iz + h_prev_t @ W_hz + b_z)
        dz_pre = dz_t * z_t * (1 - z_t)
        dW_iz += xt.T @ dz_pre
        dW_hz += h_prev_t.T @ dz_pre
        db_z += dz_pre.sum(axis=0)
        dx[:, t, :] += dz_pre @ W_iz.T
        dh_prev_t += dz_pre @ W_hz.T
        dh = dh_prev_t
    grads = [dW_ir, dW_hr, db_r, dW_iz, dW_hz, db_z, dW_in, dW_hn, db_n]
    return grads, dx

def main():
    card = json.load(open(sys.argv[1]))
    # Build byte -> class index mapping
    class_chars = card["class_chars"]
    byte_to_class = {ord(ch): i for i, ch in enumerate(class_chars)}
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # Convert to class indices
    X = np.vectorize(byte_to_class.get)(X_bytes).astype(np.int32)
    y = np.vectorize(byte_to_class.get)(y_bytes).astype(np.int32)
    n = X.shape[0]
    # Shuffle with fixed seed
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    X, y = X[order], y[order]
    # Initialize parameters
    # Embedding: (VOCAB_SIZE, EMBED_DIM)
    embed = rng.normal(0, 0.01, (VOCAB_SIZE, EMBED_DIM)).astype(np.float32)
    # GRU params
    def init_weights(fan_in, fan_out):
        return rng.uniform(-math.sqrt(6.0 / fan_in), math.sqrt(6.0 / fan_in), (fan_in, fan_out)).astype(np.float32)
    W_ir = init_weights(EMBED_DIM, 3 * HIDDEN_DIM)[:, :HIDDEN_DIM]
    W_hr = init_weights(HIDDEN_DIM, 3 * HIDDEN_DIM)[:, :HIDDEN_DIM]
    b_r = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W_iz = init_weights(EMBED_DIM, 3 * HIDDEN_DIM)[:, HIDDEN_DIM:2*HIDDEN_DIM]
    W_hz = init_weights(HIDDEN_DIM, 3 * HIDDEN_DIM)[:, HIDDEN_DIM:2*HIDDEN_DIM]
    b_z = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W_in = init_weights(EMBED_DIM, 3 * HIDDEN_DIM)[:, 2*HIDDEN_DIM:]
    W_hn = init_weights(HIDDEN_DIM, 3 * HIDDEN_DIM)[:, 2*HIDDEN_DIM:]
    b_n = np.zeros(HIDDEN_DIM, dtype=np.float32)
    # Output layer
    W_out = init_weights(HIDDEN_DIM, VOCAB_SIZE)
    b_out = np.zeros(VOCAB_SIZE, dtype=np.float32)
    params = [W_ir, W_hr, b_r, W_iz, W_hz, b_z, W_in, W_hn, b_n, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH_SIZE):
            idx = order[s:s + BATCH_SIZE]
            x_idx = X[idx]  # (B, 16)
            yy = y[idx]
            B = len(idx)
            # Embed
            x_emb = embed[x_idx]  # (B, 16, E)
            # Forward GRU
            h0 = np.zeros((B, HIDDEN_DIM), dtype=np.float32)
            h_seq, cache = gru_forward(x_emb, h0, params)
            h_last = h_seq[:, -1, :]  # (B, H)
            # Output logits
            logits = h_last @ W_out + b_out  # (B, V)
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient
            dlogits = probs.copy()
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B
            # Backprop output
            dW_out = h_last.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh_last = dlogits @ W_out.T
            # Backprop GRU
            gru_grads, dx_emb = gru_backward(dh_last, cache, params)
            # Backprop embedding
            dembed = np.zeros_like(embed)
            for i in range(B):
                for t_step in range(CONTEXT_LEN):
                    dembed[x_idx[i, t_step]] += dx_emb[i, t_step]
            # Add L2 regularization
            for i, p in enumerate(params):
                if p.ndim == 2:  # weight matrices
                    gru_grads[i] += L2 * p if i < 9 else (L2 * p if i == 9 else 0)
            # Combine all gradients
            all_grads = gru_grads + [dW_out, db_out]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, all_grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # Update embedding separately
            dembed += L2 * embed
            m_embed = BETA1 * m_embed + (1 - BETA1) * dembed if 'm_embed' in locals() else dembed
            v_embed = BETA2 * v_embed + (1 - BETA2) * (dembed * dembed) if 'v_embed' in locals() else dembed * dembed
            m_hat_e = m_embed / (1 - BETA1 ** t)
            v_hat_e = v_embed / (1 - BETA2 ** t)
            embed -= LR * m_hat_e / (np.sqrt(v_hat_e) + EPS)
    # Save weights
    out_bytes = struct.pack("<5i", MAGIC, EMBED_DIM, HIDDEN_DIM, VOCAB_SIZE, CONTEXT_LEN)
    out_bytes += embed.astype("<f4").tobytes()
    for p in params:
        out_bytes += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], V = hd[3], T = hd[4];
    if (E <= 0 || H <= 0 || V != 65 || T != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    float *ptr = (float *)(hd + 5);
    float *embed = ptr; ptr += V * E;
    float *W_ir = ptr; ptr += E * H;
    float *W_hr = ptr; ptr += H * H;
    float *b_r = ptr; ptr += H;
    float *W_iz = ptr; ptr += E * H;
    float *W_hz = ptr; ptr += H * H;
    float *b_z = ptr; ptr += H;
    float *W_in = ptr; ptr += E * H;
    float *W_hn = ptr; ptr += H * H;
    float *b_n = ptr; ptr += H;
    float *W_out = ptr; ptr += H * V;
    float *b_out = ptr; ptr += V;
    long expected = 20 + 4L * (V * E + E * H * 3 + H * 3 + H * H * 3 + H * V + V);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n_gate = malloc(H * sizeof(float));
    float *logits = malloc(V * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *h_new = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != T) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, T); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < T; t++) {
            uint8_t byte = xi[t];
            if (byte >= V) { fprintf(stderr, "byte %d out of vocab\n", byte); return 3; }
            // Embedding lookup
            const float *e = embed + byte * E;
            memcpy(x_emb, e, E * sizeof(float));
            // GRU step
            for (int j = 0; j < H; j++) {
                float sum_r = b_r[j], sum_z = b_z[j], sum_n = b_n[j];
                for (int k_in = 0; k_in < E; k_in++) {
                    sum_r += x_emb[k_in] * W_ir[k_in * H + j];
                    sum_z += x_emb[k_in] * W_iz[k_in * H + j];
                    sum_n += x_emb[k_in] * W_in[k_in * H + j];
                }
                for (int k_h = 0; k_h < H; k_h++) {
                    sum_r += h[k_h] * W_hr[k_h * H + j];
                    sum_z += h[k_h] * W_hz[k_h * H + j];
                }
                r[j] = sigmoid_f(sum_r);
                z[j] = sigmoid_f(sum_z);
            }
            for (int j = 0; j < H; j++) {
                float sum_n = b_n[j];
                for (int k_in = 0; k_in < E; k_in++) sum_n += x_emb[k_in] * W_in[k_in * H + j];
                for (int k_h = 0; k_h < H; k_h++) sum_n += r[k_h] * h[k_h] * W_hn[k_h * H + j];
                n_gate[j] = tanh_f(sum_n);
                h_new[j] = (1.0f - z[j]) * n_gate[j] + z[j] * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // Output layer
        for (int c = 0; c < V; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * V + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```