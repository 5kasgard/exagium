```hypothesis
Family: label-gru. A small GRU (64 hidden units, 32-dim embeddings) processes the 16-byte context sequentially, capturing positional dependencies better than fixed-window MLPs or n-grams. It should exceed the 0.5157 accuracy of label-kn (Kneser-Ney) while keeping inference cost low (~20k Ir/item). If dev accuracy remains below 0.5157, the sequential inductive bias is insufficient for this task.
```

```python
"""label-gru: GRU language model for 16-byte context, 65-class next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
E = 32          # embedding dim
H = 64          # GRU hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-5
MAX_EPOCHS = 30
SEED = 1
VAL_FRACTION = 0.2  # last 20% for tuning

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
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # Build byte->class index map (256 entries, 255 for unknown)
    byte2cls = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte2cls[ord(ch)] = idx

    # Load data
    X_recs = records(sys.argv[2])       # each 16 bytes
    y_recs = records(sys.argv[3])       # each 1 byte
    n = len(X_recs)
    assert all(len(r) == d for r in X_recs)
    assert all(len(r) == 1 for r in y_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(b"".join(y_recs), dtype=np.uint8)

    # Map input bytes to class indices (0..64)
    X_idx = byte2cls[X]                 # (n, d)
    # All input bytes should be valid
    assert np.all(X_idx != 255)

    # Split: last 20% for validation (tuning)
    split = int(n * (1 - VAL_FRACTION))
    X_tr, X_val = X_idx[:split], X_idx[split:]
    y_tr, y_val = y[:split], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameter initialization (float32)
    def xavier(in_dim, out_dim):
        return (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / (in_dim + out_dim))).astype(np.float32)

    params = {}
    params['emb'] = xavier(C, E)
    # GRU gates: z, r, h
    for gate in ['z', 'r', 'h']:
        params[f'W_{gate}'] = xavier(E, H)
        params[f'U_{gate}'] = xavier(H, H)
        params[f'b_{gate}'] = np.zeros(H, np.float32)
    params['V'] = xavier(H, C)
    params['c'] = np.zeros(C, np.float32)

    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0

    def forward_batch(Xb, yb):
        """Xb: (B, d) int32, yb: (B,) int64. Returns loss, grads dict."""
        B = Xb.shape[0]
        # Forward pass
        h = np.zeros((B, H), np.float32)
        # Store intermediates for backward
        cache = {
            'x_t': [], 'h_prev': [], 'z': [], 'r': [], 'h_tilde': [], 'h': []
        }
        for t_step in range(d):
            x_t = params['emb'][Xb[:, t_step]]          # (B, E)
            h_prev = h.copy()
            z = sigmoid(x_t @ params['W_z'] + h_prev @ params['U_z'] + params['b_z'])
            r = sigmoid(x_t @ params['W_r'] + h_prev @ params['U_r'] + params['b_r'])
            h_tilde = np.tanh(x_t @ params['W_h'] + (r * h_prev) @ params['U_h'] + params['b_h'])
            h = (1 - z) * h_prev + z * h_tilde
            cache['x_t'].append(x_t)
            cache['h_prev'].append(h_prev)
            cache['z'].append(z)
            cache['r'].append(r)
            cache['h_tilde'].append(h_tilde)
            cache['h'].append(h)
        # Output
        logits = h @ params['V'] + params['c']           # (B, C)
        # Softmax + cross-entropy
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(B), yb] + 1e-12))
        # L2 regularization
        l2_loss = 0.0
        for k, v in params.items():
            if 'b_' not in k and k != 'c':
                l2_loss += 0.5 * L2 * np.sum(v * v)
        loss += l2_loss

        # Backward
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        # dlogits
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # Output layer
        grads['V'] = cache['h'][-1].T @ dlogits + L2 * params['V']
        grads['c'] = np.sum(dlogits, axis=0)

        dh_next = dlogits @ params['V'].T                # (B, H)

        # Backprop through time
        for t_step in reversed(range(d)):
            h_prev = cache['h_prev'][t_step]
            z = cache['z'][t_step]
            r = cache['r'][t_step]
            h_tilde = cache['h_tilde'][t_step]
            x_t = cache['x_t'][t_step]

            # dh = dh_next + (1-z)*dh_next_from_future? Actually h is used in next step via h_prev.
            # We already have dh_next as gradient w.r.t h at this step (from output or next step).
            dh = dh_next

            # h = (1-z)*h_prev + z*h_tilde
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)
            dz = dh * (h_tilde - h_prev)

            # h_tilde = tanh(x_t @ W_h + (r * h_prev) @ U_h + b_h)
            dtanh = dh_tilde * dtanh(h_tilde)
            grads['W_h'] += x_t.T @ dtanh + L2 * params['W_h']
            grads['U_h'] += (r * h_prev).T @ dtanh + L2 * params['U_h']
            grads['b_h'] += np.sum(dtanh, axis=0)
            dx_t_h = dtanh @ params['W_h'].T
            d_rh_prev = dtanh @ params['U_h'].T
            dr = np.sum(d_rh_prev * h_prev, axis=1, keepdims=True) * dsigmoid(r)
            dh_prev += d_rh_prev * r

            # z = sigmoid(...)
            dz_sig = dz * dsigmoid(z)
            grads['W_z'] += x_t.T @ dz_sig + L2 * params['W_z']
            grads['U_z'] += h_prev.T @ dz_sig + L2 * params['U_z']
            grads['b_z'] += np.sum(dz_sig, axis=0)
            dx_t_z = dz_sig @ params['W_z'].T
            dh_prev += dz_sig @ params['U_z'].T

            # r = sigmoid(...)
            grads['W_r'] += x_t.T @ dr + L2 * params['W_r']
            grads['U_r'] += h_prev.T @ dr + L2 * params['U_r']
            grads['b_r'] += np.sum(dr, axis=0)
            dx_t_r = dr @ params['W_r'].T
            dh_prev += dr @ params['U_r'].T

            # dx_t total
            dx_t = dx_t_h + dx_t_z + dx_t_r
            # Embedding gradient
            np.add.at(grads['emb'], Xb[:, t_step], dx_t)

            dh_next = dh_prev  # for next (earlier) time step

        return loss, grads

    def evaluate(Xd, yd):
        B = Xd.shape[0]
        h = np.zeros((B, H), np.float32)
        for t_step in range(d):
            x_t = params['emb'][Xd[:, t_step]]
            z = sigmoid(x_t @ params['W_z'] + h @ params['U_z'] + params['b_z'])
            r = sigmoid(x_t @ params['W_r'] + h @ params['U_r'] + params['b_r'])
            h_tilde = np.tanh(x_t @ params['W_h'] + (r * h) @ params['U_h'] + params['b_h'])
            h = (1 - z) * h + z * h_tilde
        logits = h @ params['V'] + params['c']
        preds = np.argmax(logits, axis=1)
        return np.mean(preds == yd)

    # Training loop with early stopping on validation
    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    order = np.arange(n_tr)

    for epoch in range(1, MAX_EPOCHS + 1):
        rng.shuffle(order)
        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = forward_batch(Xb, yb)
            epoch_loss += loss
            n_batches += 1
            # Adam update
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m[:] = 0.9 * m + 0.1 * g
                v[:] = 0.999 * v + 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = {k: v.copy() for k, v in params.items()}
        # print(f"Epoch {epoch}: loss {epoch_loss/n_batches:.4f}, val_acc {val_acc:.4f}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    params = best_params
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    X_full, y_full = X_idx, y
    n_full = n
    order = np.arange(n_full)
    for epoch in range(best_epoch):
        rng.shuffle(order)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_full[idx], y_full[idx]
            _, grads = forward_batch(Xb, yb)
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m[:] = 0.9 * m + 0.1 * g
                v[:] = 0.999 * v + 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic(4), d,E,H,C(4*4), map[256], then all floats in order:
    # emb(C*E), W_z(E*H), U_z(H*H), b_z(H), W_r(E*H), U_r(H*H), b_r(H),
    # W_h(E*H), U_h(H*H), b_h(H), V(H*C), c(C)
    magic = 0x47525531  # 'GRU1'
    float_count = (C*E + 3*(E*H + H*H + H) + H*C + C)
    total_bytes = 4 + 4*4 + 256 + 4*float_count
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<I", magic))
        f.write(struct.pack("<4i", d, E, H, C))
        f.write(byte2cls.tobytes())
        # Write floats in defined order
        f.write(params['emb'].astype("<f4").tobytes())
        for gate in ['z', 'r', 'h']:
            f.write(params[f'W_{gate}'].astype("<f4").tobytes())
            f.write(params[f'U_{gate}'].astype("<f4").tobytes())
            f.write(params[f'b_{gate}'].astype("<f4").tobytes())
        f.write(params['V'].astype("<f4").tobytes())
        f.write(params['c'].astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 4 + 16 + 256) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = wbuf[0] | wbuf[1]<<8 | wbuf[2]<<16 | (uint32_t)wbuf[3]<<24;
    if (magic != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hdr = (int32_t*)(wbuf + 4);
    int d = hdr[0], E = hdr[1], H = hdr[2], C = hdr[3];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    unsigned char *map = wbuf + 4 + 16;  // 256 bytes
    float *pf = (float*)(wbuf + 4 + 16 + 256);
    long expected_floats = (long)C*E + 3L*(E*H + H*H + H) + (long)H*C + C;
    if (nw != 4 + 16 + 256 + 4L * expected_floats) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 4+16+256+4L*expected_floats);
        return 3;
    }

    // Pointers into weight arrays
    float *emb = pf; pf += C*E;
    float *W_z = pf; pf += E*H;
    float *U_z = pf; pf += H*H;
    float *b_z = pf; pf += H;
    float *W_r = pf; pf += E*H;
    float *U_r = pf; pf += H*H;
    float *b_r = pf; pf += H;
    float *W_h = pf; pf += E*H;
    float *U_h = pf; pf += H*H;
    float *b_h = pf; pf += H;
    float *V = pf; pf += H*C;
    float *c = pf; pf += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float*)calloc(H, sizeof(float));
    float *h_new = (float*)malloc(H * sizeof(float));
    float *x_t = (float*)malloc(E * sizeof(float));
    float *logits = (float*)malloc(C * sizeof(float));
    float *tmpH = (float*)malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int t = 0; t < d; t++) {
            // Embedding lookup
            int cls = map[xi[t]];
            if (cls == 255) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[t], t); return 3; }
            const float *emb_row = emb + cls * E;
            memcpy(x_t, emb_row, E * sizeof(float));

            // GRU step
            // z = sigmoid(x_t W_z + h U_z + b_z)
            // r = sigmoid(x_t W_r + h U_r + b_r)
            // h_tilde = tanh(x_t W_h + (r*h) U_h + b_h)
            // h_new = (1-z)*h + z*h_tilde

            // Compute x_t W_z
            for (int j = 0; j < H; j++) tmpH[j] = b_z[j];
            for (int e = 0; e < E; e++) {
                float xte = x_t[e];
                const float *Wz_col = W_z + e*H;
                for (int j = 0; j < H; j++) tmpH[j] += xte * Wz_col[j];
            }
            for (int j = 0; j < H; j++) {
                float sum = 0;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U_z[k2*H + j];
                tmpH[j] += sum;
            }
            for (int j = 0; j < H; j++) tmpH[j] = sigmoid(tmpH[j]);
            float *z = tmpH; // reuse tmpH for z

            // Compute x_t W_r
            for (int j = 0; j < H; j++) tmpH[j] = b_r[j];
            for (int e = 0; e < E; e++) {
                float xte = x_t[e];
                const float *Wr_col = W_r + e*H;
                for (int j = 0; j < H; j++) tmpH[j] += xte * Wr_col[j];
            }
            for (int j = 0; j < H; j++) {
                float sum = 0;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U_r[k2*H + j];
                tmpH[j] += sum;
            }
            for (int j = 0; j < H; j++) tmpH[j] = sigmoid(tmpH[j]);
            float *r = tmpH; // reuse tmpH for r

            // Compute r * h
            for (int j = 0; j < H; j++) tmpH[j] = r[j] * h[j];

            // Compute x_t W_h
            for (int j = 0; j < H; j++) h_new[j] = b_h[j];
            for (int e = 0; e < E; e++) {
                float xte = x_t[e];
                const float *Wh_col = W_h + e*H;
                for (int j = 0; j < H; j++) h_new[j] += xte * Wh_col[j];
            }
            // Add (r*h) U_h
            for (int j = 0; j < H; j++) {
                float sum = 0;
                for (int k2 = 0; k2 < H; k2++) sum += tmpH[k2] * U_h[k2*H + j];
                h_new[j] += sum;
            }
            for (int j = 0; j < H; j++) h_new[j] = tanh_f(h_new[j]);

            // h_new = (1-z)*h + z*h_new
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_new[j];
            }
        }

        // Output layer: logits = h V + c
        for (int cls = 0; cls < C; cls++) {
            float sum = c[cls];
            for (int j = 0; j < H; j++) sum += h[j] * V[j*C + cls];
            logits[cls] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) if (logits[cls] > logits[best]) best = cls;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```