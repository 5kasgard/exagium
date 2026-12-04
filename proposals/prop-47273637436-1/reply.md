```hypothesis
Family: label-gru (GRU sequence model). A character-level GRU with shared embeddings captures variable-length dependencies in the 16-byte context, outperforming fixed-order n-grams. It adds modest parameters (D=32, H=64) and computes in O(seq_len * H^2) per item. If dev accuracy ≤ 0.5157, the model fails to beat the Kneser-Ney baseline.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on the last 20% of train.in)
D = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000  # max samples per epoch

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
    seq_len = X.shape[1]
    assert seq_len == 16

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, D)
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    # GRU weights
    scale = math.sqrt(6.0 / (D + H))
    W_z = (rng.uniform(-1, 1, (D, H)) * scale).astype(np.float32)
    W_r = (rng.uniform(-1, 1, (D, H)) * scale).astype(np.float32)
    W_h = (rng.uniform(-1, 1, (D, H)) * scale).astype(np.float32)
    scale_u = math.sqrt(6.0 / (H + H))
    U_z = (rng.uniform(-1, 1, (H, H)) * scale_u).astype(np.float32)
    U_r = (rng.uniform(-1, 1, (H, H)) * scale_u).astype(np.float32)
    U_h = (rng.uniform(-1, 1, (H, H)) * scale_u).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    # Output
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [E, W_z, W_r, W_h, U_z, U_r, U_h, b_z, b_r, b_h, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # Forward pass
            emb = E[x_batch]  # (B, 16, D)
            h = np.zeros((B, H), np.float32)
            xs = []
            hs_prev = []
            zs = []
            rs = []
            h_tildes = []
            hs = []

            for t_step in range(seq_len):
                x_t = emb[:, t_step, :]
                xs.append(x_t)
                hs_prev.append(h.copy())

                z = 1.0 / (1.0 + np.exp(-(x_t @ W_z + h @ U_z + b_z)))
                r = 1.0 / (1.0 + np.exp(-(x_t @ W_r + h @ U_r + b_r)))
                h_tilde = np.tanh(x_t @ W_h + (r * h) @ U_h + b_h)
                h = (1 - z) * h_tilde + z * h

                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)
                hs.append(h.copy())

            logits = h @ W_out + b_out
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backward pass
            grad_W_out = h.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0) + L2 * b_out
            grad_h = grad_logits @ W_out.T

            grad_E = np.zeros_like(E)
            grad_W_z = np.zeros_like(W_z)
            grad_W_r = np.zeros_like(W_r)
            grad_W_h = np.zeros_like(W_h)
            grad_U_z = np.zeros_like(U_z)
            grad_U_r = np.zeros_like(U_r)
            grad_U_h = np.zeros_like(U_h)
            grad_b_z = np.zeros_like(b_z)
            grad_b_r = np.zeros_like(b_r)
            grad_b_h = np.zeros_like(b_h)

            for t_step in reversed(range(seq_len)):
                x_t = xs[t_step]
                h_prev = hs_prev[t_step]
                z = zs[t_step]
                r = rs[t_step]
                h_tilde = h_tildes[t_step]
                h_cur = hs[t_step]

                grad_h_tilde = grad_h * (1 - z)
                grad_z = grad_h * (h_prev - h_tilde)
                grad_h_prev = grad_h * z

                grad_z_pre = grad_z * z * (1 - z)
                grad_W_z += x_t.T @ grad_z_pre
                grad_U_z += h_prev.T @ grad_z_pre
                grad_b_z += grad_z_pre.sum(axis=0)

                grad_h_tilde_pre = grad_h_tilde * (1 - h_tilde**2)
                grad_r = (grad_h_tilde_pre @ U_h.T) * h_prev
                grad_h_prev += (grad_h_tilde_pre @ U_h.T) * r

                grad_r_pre = grad_r * r * (1 - r)
                grad_W_r += x_t.T @ grad_r_pre
                grad_U_r += h_prev.T @ grad_r_pre
                grad_b_r += grad_r_pre.sum(axis=0)

                grad_W_h += x_t.T @ grad_h_tilde_pre
                grad_U_h += (r * h_prev).T @ grad_h_tilde_pre
                grad_b_h += grad_h_tilde_pre.sum(axis=0)

                grad_x_t = (grad_z_pre @ W_z.T + grad_r_pre @ W_r.T + grad_h_tilde_pre @ W_h.T)
                indices = x_batch[:, t_step]
                np.add.at(grad_E, indices, grad_x_t)

                grad_h = grad_h_prev

            grad_E += L2 * E
            grad_W_z += L2 * W_z
            grad_W_r += L2 * W_r
            grad_W_h += L2 * W_h
            grad_U_z += L2 * U_z
            grad_U_r += L2 * U_r
            grad_U_h += L2 * U_h
            grad_b_z += L2 * b_z
            grad_b_r += L2 * b_r
            grad_b_h += L2 * b_h

            grads = [grad_E, grad_W_z, grad_W_r, grad_W_h, grad_U_z, grad_U_r, grad_U_h,
                     grad_b_z, grad_b_r, grad_b_h, grad_W_out, grad_b_out]

            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, D, H, C, seq_len)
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
    if (fread(b, 1,