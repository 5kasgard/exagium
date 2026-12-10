```hypothesis
Propose label-gru: a small GRU that reads the 16-byte context sequentially, using shared embeddings and a 64-unit hidden state. Character-level language modeling benefits from sequential processing; GRUs capture long-range dependencies better than fixed-window MLPs or n-grams. With ~25k parameters it stays fast at inference. If dev accuracy does not exceed 0.5157 (Kneser-Ney), the hypothesis fails.
```
```python
"""label-gru: GRU language model for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
E = 32          # embedding size
H = 64          # GRU hidden size
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 30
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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # mapping from byte value (0-255) to class index 0..64, 255 for unseen
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # already class indices 0..64
    n = X_bytes.shape[0]

    # convert input bytes to class indices
    X = byte_to_idx[X_bytes]   # (n, d) uint8, values 0..64
    # sanity: ensure no unseen bytes
    assert np.all(X < C), "unseen byte in training input"

    # parameters (float32)
    rng = np.random.default_rng(SEED)
    # embeddings: (C, E)
    emb = (rng.normal(0, 0.01, (C, E))).astype(np.float32)
    # GRU weights: (E+H, H) for each gate
    W_z = (rng.normal(0, np.sqrt(2.0/(E+H)), (E+H, H))).astype(np.float32)
    W_r = (rng.normal(0, np.sqrt(2.0/(E+H)), (E+H, H))).astype(np.float32)
    W_h = (rng.normal(0, np.sqrt(2.0/(E+H)), (E+H, H))).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    b_r = np.zeros(H, np.float32)
    b_h = np.zeros(H, np.float32)
    # output layer
    W_out = (rng.normal(0, np.sqrt(2.0/H), (H, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, W_r, W_h, b_z, b_r, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(idx_batch):
        """idx_batch: (B, d) int32 indices. Returns logits (B, C), and cache for backward."""
        B = idx_batch.shape[0]
        # embeddings
        x = emb[idx_batch]                 # (B, d, E)
        h = np.zeros((B, H), np.float32)
        cache = {
            'x': x,
            'h_prev': np.zeros((B, d, H), np.float32),
            'concat': np.zeros((B, d, E+H), np.float32),
            'z': np.zeros((B, d, H), np.float32),
            'r': np.zeros((B, d, H), np.float32),
            'concat_r': np.zeros((B, d, E+H), np.float32),
            'h_tilde': np.zeros((B, d, H), np.float32),
            'h': np.zeros((B, d, H), np.float32),
        }
        for step in range(d):
            x_step = x[:, step, :]                 # (B, E)
            h_prev = h
            cache['h_prev'][:, step, :] = h_prev
            concat = np.concatenate([x_step, h_prev], axis=1)   # (B, E+H)
            cache['concat'][:, step, :] = concat
            z = sigmoid(concat @ W_z + b_z)
            r = sigmoid(concat @ W_r + b_r)
            cache['z'][:, step, :] = z
            cache['r'][:, step, :] = r
            concat_r = np.concatenate([x_step, r * h_prev], axis=1)
            cache['concat_r'][:, step, :] = concat_r
            h_tilde = np.tanh(concat_r @ W_h + b_h)
            cache['h_tilde'][:, step, :] = h_tilde
            h = (1 - z) * h_prev + z * h_tilde
            cache['h'][:, step, :] = h
        logits = h @ W_out + b_out
        return logits, cache

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # dlogits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # gradients for output layer
        h_last = cache['h'][:, -1, :]   # (B, H)
        dW_out = h_last.T @ dlogits
        db_out = dlogits.sum(axis=0)
        dh = dlogits @ W_out.T          # (B, H)

        # initialize parameter gradients
        dW_z = np.zeros_like(W_z)
        dW_r = np.zeros_like(W_r)
        dW_h = np.zeros_like(W_h)
        db_z = np.zeros_like(b_z)
        db_r = np.zeros_like(b_r)
        db_h = np.zeros_like(b_h)
        demb = np.zeros_like(emb)

        # backprop through time
        for step in reversed(range(d)):
            h_prev = cache['h_prev'][:, step, :]
            concat = cache['concat'][:, step, :]
            z = cache['z'][:, step, :]
            r = cache['r'][:, step, :]
            concat_r = cache['concat_r'][:, step, :]
            h_tilde = cache['h_tilde'][:, step, :]
            h_cur = cache['h'][:, step, :]
            x_step = cache['x'][:, step, :]

            # dh comes from next step (or output layer for last step)
            # h_cur = (1-z)*h_prev + z*h_tilde
            dz = dh * (h_tilde - h_prev)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)

            # z = sigmoid(concat @ W_z + b_z)
            dz_pre = dz * z * (1 - z)
            dW_z += concat.T @ dz_pre
            db_z += dz_pre.sum(axis=0)
            dconcat_z = dz_pre @ W_z.T

            # r = sigmoid(concat @ W_r + b_r)
            dr_pre = (dh_tilde * (1 - h_tilde**2) @ W_h.T)[:, E:] * (r * (1 - r))  # only h_prev part
            # Actually, dh_tilde flows into concat_r: concat_r = [x_step, r*h_prev]
            # Let's compute properly:
            # h_tilde = tanh(concat_r @ W_h + b_h)
            dh_tilde_pre = dh_tilde * (1 - h_tilde**2)
            dW_h += concat_r.T @ dh_tilde_pre
            db_h += dh_tilde_pre.sum(axis=0)
            dconcat_r = dh_tilde_pre @ W_h.T
            # split dconcat_r into dx_step and d(r*h_prev)
            dx_step_r = dconcat_r[:, :E]
            drh = dconcat_r[:, E:]
            # r*h_prev: drh = dr * h_prev + r * dh_prev_r
            dr = (drh * h_prev).sum(axis=1)  # wait, drh is (B, H), h_prev is (B, H) -> elementwise product then sum over H? No, dr is (B, H) per gate unit.
            # Actually, r is (B, H), h_prev is (B, H). The product is elementwise: (r*h_prev)_j = r_j * h_prev_j.
            # So gradient wrt r_j is drh_j * h_prev_j.
            dr = drh * h_prev
            dr_pre = dr * r * (1 - r)
            dW_r += concat.T @ dr_pre
            db_r += dr_pre.sum(axis=0)
            dconcat_r_gate = dr_pre @ W_r.T

            # gradient wrt h_prev from r*h_prev path
            dh_prev_r = drh * r

            # total dconcat = dconcat_z + dconcat_r_gate
            dconcat = dconcat_z + dconcat_r_gate
            dx_step_zr = dconcat[:, :E]
            dh_prev_zr = dconcat[:, E:]

            # total dh_prev
            dh_prev_total = dh_prev + dh_prev_r + dh_prev_zr

            # gradient wrt x_step from all paths
            dx_step = dx_step_zr + dx_step_r
            # accumulate embedding gradients
            idx_step = idx_batch[:, step]
            np.add.at(demb, idx_step, dx_step)

            # pass dh_prev_total to previous step
            dh = dh_prev_total

        # L2 regularization
        for p, dp in zip(params, [demb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]):
            dp += L2 * p

        grads = [demb, dW_z, dW_r, dW_h, db_z, db_r, db_h, dW_out, db_out]
        return loss, grads

    # training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            if len(idx) < BATCH:
                continue
            x_batch = X[idx].astype(np.int32)
            y_batch = y[idx]
            logits, cache = forward_batch(x_batch)
            loss, grads = loss_and_grad(logits, y_batch, cache)
            epoch_loss += loss
            batches += 1

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                # clip
                np.clip(g, -CLIP, CLIP, out=g)
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        if epoch % 5 == 0:
            print(f"epoch {epoch} loss {epoch_loss/batches:.4f}", file=sys.stderr)

    # export weights
    # format: magic, d, E, H, C, map[256], emb[C*E], W_z[(E+H)*H], W_r, W_h, b_z[H], b_r[H], b_h[H], W_out[H*C], b_out[C]
    magic = 0x47525531  # 'GRU1'
    total_bytes = (16 + 256 + 4*(C*E + 3*(E+H)*H + 3*H + H*C + C))
    # pack
    out = bytearray()
    out += struct.pack("<5I", magic, d, E, H, C)
    out += byte_to_idx.tobytes()
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

    if len(out) != total_bytes:
        print(f"weight size mismatch: {len(out)} vs {total_bytes}", file=sys.stderr)
        sys.exit(1)

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weight format: see train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 256 + 4L*(C*E + 3*(E+H)*H + 3*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *map = wb + 16;
    float *emb = (float *)(map + 256);
    float *W_z = emb + C*E;
    float *W_r = W_z + (E+H)*H;
    float *W_h = W_r + (E+H)*H;
    float *b_z = W_h + (E+H)*H;
    float *b_r = b_z + H;
    float *b_h = b_r + H;
    float *W_out = b_h + H;
    float *b_out = W_out + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // allocate buffers on stack (max sizes: E=32, H=64, C=65, d=16)
    float h[64];
    float x_emb[32];
    float concat[96];   // E+H
    float z[64], r[64], h_tilde[64];
    float concat_r[96];
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // init hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            uint8_t byte = xi[step];
            uint8_t idx = map[byte];
            if (idx >= C) { fprintf(stderr, "unseen byte %d at item %ld step %d\n", byte, i, step); return 3; }

            // embedding lookup
            const float *emb_row = emb + idx * E;
            memcpy(x_emb, emb_row, E * sizeof(float));

            // concat = [x_emb, h]
            memcpy(concat, x_emb, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));

            // z = sigmoid(concat @ W_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat[k2] * W_z[k2*H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(concat @ W_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat[k2] * W_r[k2*H + j];
                r[j] = sigmoid(sum);
            }
            // concat_r = [x_emb, r * h]
            memcpy(concat_r, x_emb, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];

            // h_tilde = tanh(concat_r @ W_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat_r[k2] * W_h[k2*H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1 - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // output logits
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j*C + c];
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