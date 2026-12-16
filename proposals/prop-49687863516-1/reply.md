```hypothesis
Family: label-gru (GRU sequence model with embeddings). The 16-byte context is a character sequence; a small GRU captures sequential dependencies better than bag-of-features (label-linear) or n-grams. If dev accuracy ≤ 0.5157 (label-kn), the hypothesis fails.
```
```python
"""GRU sequence model for next-character prediction (label-gru).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic 'GRU1' (0x31555247), int32 d, V, E, H, C
  uint8 map[256] (byte->index, 255=unk)
  float32 emb[V][E]
  float32 Wz[E][H], Wr[E][H], Wh[E][H]
  float32 Uz[H][H], Ur[H][H], Uh[H][H]
  float32 bz[H], br[H], bh[H]
  float32 Wout[H][C], bout[C]
"""
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 32          # embedding dim
H = 64          # GRU hidden size
LR = 1e-3       # Adam learning rate
BATCH = 64
EPOCHS = 20
SEED = 1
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
    class_chars = card["class_chars"]   # list of 65 chars
    C = card["classes"]                 # 65
    V = len(class_chars)                # 65

    # byte -> index mapping
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # load data
    X_recs = records(sys.argv[2])       # each 16 bytes
    y_recs = records(sys.argv[3])       # each 1 byte (class index)
    N = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(N, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # map input bytes to indices
    X_idx = byte_to_idx[X]              # (N, d) int64

    rng = np.random.default_rng(SEED)

    # initialize parameters
    scale = lambda n: math.sqrt(6.0 / n)
    emb = (rng.uniform(-1, 1, (V, E)) * scale(V + E)).astype(np.float32)

    Wz = (rng.uniform(-1, 1, (E, H)) * scale(E + H)).astype(np.float32)
    Wr = (rng.uniform(-1, 1, (E, H)) * scale(E + H)).astype(np.float32)
    Wh = (rng.uniform(-1, 1, (E, H)) * scale(E + H)).astype(np.float32)

    Uz = (rng.uniform(-1, 1, (H, H)) * scale(H + H)).astype(np.float32)
    Ur = (rng.uniform(-1, 1, (H, H)) * scale(H + H)).astype(np.float32)
    Uh = (rng.uniform(-1, 1, (H, H)) * scale(H + H)).astype(np.float32)

    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)

    Wout = (rng.uniform(-1, 1, (H, C)) * scale(H + C)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(idx_batch, h0=None):
        """idx_batch: (B, d) int64. Returns (logits, cache)"""
        B = idx_batch.shape[0]
        if h0 is None:
            h = np.zeros((B, H), np.float32)
        else:
            h = h0
        # cache for backward: store h at each step, and gates
        h_seq = np.zeros((B, d, H), np.float32)
        z_seq = np.zeros((B, d, H), np.float32)
        r_seq = np.zeros((B, d, H), np.float32)
        h_tilde_seq = np.zeros((B, d, H), np.float32)
        x_emb_seq = np.zeros((B, d, E), np.float32)
        for step in range(d):
            x_idx = idx_batch[:, step]                 # (B,)
            x_emb = emb[x_idx]                         # (B, E)
            x_emb_seq[:, step] = x_emb
            z = sigmoid(x_emb @ Wz + h @ Uz + bz)      # (B, H)
            r = sigmoid(x_emb @ Wr + h @ Ur + br)
            h_tilde = np.tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            h = (1 - z) * h + z * h_tilde
            h_seq[:, step] = h
            z_seq[:, step] = z
            r_seq[:, step] = r
            h_tilde_seq[:, step] = h_tilde
        logits = h @ Wout + bout                       # (B, C)
        cache = (h_seq, z_seq, r_seq, h_tilde_seq, x_emb_seq)
        return logits, cache

    def loss_and_grad(idx_batch, y_batch):
        B = idx_batch.shape[0]
        logits, cache = forward_batch(idx_batch)
        # softmax + cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # backward through output layer
        h_last = cache[0][:, -1]           # (B, H)
        dWout = h_last.T @ dlogits
        dbout = dlogits.sum(axis=0)
        dh_next = dlogits @ Wout.T         # (B, H)

        # initialize param grads
        grads = [np.zeros_like(p) for p in params]
        grads[-2] = dWout
        grads[-1] = dbout

        # BPTT
        dh = dh_next
        for step in reversed(range(d)):
            h = cache[0][:, step]          # (B, H)
            z = cache[1][:, step]
            r = cache[2][:, step]
            h_tilde = cache[3][:, step]
            x_emb = cache[4][:, step]      # (B, E)
            h_prev = cache[0][:, step-1] if step > 0 else np.zeros((B, H), np.float32)

            # dh = dh_next + dh_from_future (already in dh)
            # h = (1-z)*h_prev + z*h_tilde
            dz = dh * (h_tilde - h_prev)                    # (B, H)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)

            # z = sigmoid(xWz + h_prev Uz + bz)
            dz_pre = dz * z * (1 - z)
            grads[1] += x_emb.T @ dz_pre       # Wz
            grads[4] += h_prev.T @ dz_pre      # Uz
            grads[7] += dz_pre.sum(axis=0)     # bz
            dx_emb_z = dz_pre @ Wz.T
            dh_prev += dz_pre @ Uz.T

            # r = sigmoid(xWr + h_prev Ur + br)
            dr_pre = (dh_tilde * (1 - h_tilde**2)) * (h_prev @ Uh.T)  # wait, need to compute dr properly
            # Actually: h_tilde = tanh(xWh + (r*h_prev) Uh + bh)
            # Let's recompute dh_tilde pre-activation
            dh_tilde_pre = dh_tilde * (1 - h_tilde**2)
            # (r*h_prev) Uh part: gradient w.r.t r is (h_prev * dh_tilde_pre) @ Uh.T
            dr = np.sum(h_prev * (dh_tilde_pre @ Uh.T), axis=1)  # This is wrong; need element-wise
            # Correct: dr_pre = dh_tilde_pre @ Uh.T * h_prev (element-wise) then sum over hidden? No.
            # Let's derive carefully:
            # h_tilde_pre = x_emb @ Wh + (r * h_prev) @ Uh + bh
            # d(r * h_prev) = dh_tilde_pre @ Uh.T   (B, H)
            # dr = sum over H? No, r is (B,H), h_prev is (B,H), element-wise product.
            # So d(r * h_prev) = dh_tilde_pre @ Uh.T  (B,H)
            # Then dr = d(r * h_prev) * h_prev
            dr = (dh_tilde_pre @ Uh.T) * h_prev
            dr_pre = dr * r * (1 - r)
            grads[2] += x_emb.T @ dr_pre       # Wr
            grads[5] += h_prev.T @ dr_pre      # Ur
            grads[8] += dr_pre.sum(axis=0)     # br
            dx_emb_r = dr_pre @ Wr.T
            dh_prev += dr_pre @ Ur.T

            # h_tilde = tanh(xWh + (r*h_prev) Uh + bh)
            dh_tilde_pre = dh_tilde * (1 - h_tilde**2)
            grads[3] += x_emb.T @ dh_tilde_pre       # Wh
            grads[6] += (r * h_prev).T @ dh_tilde_pre # Uh
            grads[9] += dh_tilde_pre.sum(axis=0)     # bh
            dx_emb_h = dh_tilde_pre @ Wh.T
            d_rh_prev = dh_tilde_pre @ Uh.T          # (B, H)
            # gradient w.r.t r already accounted above, now h_prev gets additional
            dh_prev += d_rh_prev * r

            # embedding gradient
            dx_emb = dx_emb_z + dx_emb_r + dx_emb_h
            idxs = idx_batch[:, step]
            np.add.at(grads[0], idxs, dx_emb)

            dh = dh_prev

        return loss, grads

    # Training loop
    n_batches = (N + BATCH - 1) // BATCH
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        epoch_loss = 0.0
        for b in range(n_batches):
            idx = order[b*BATCH:(b+1)*BATCH]
            xb = X_idx[idx]
            yb = y[idx]
            loss, grads = loss_and_grad(xb, yb)
            epoch_loss += loss * len(idx)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                # clip
                g_norm = np.sqrt(np.sum(g*g))
                if g_norm > CLIP:
                    g *= CLIP / g_norm
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        epoch_loss /= N
        # print(f"epoch {epoch+1} loss {epoch_loss:.4f}", file=sys.stderr)

    # Write weights
    magic = 0x31555247  # 'GRU1'
    # compute expected size for validation
    expected = (4*6 + 256 + V*E + 3*E*H + 3*H*H + 3*H + H*C + C) * 4
    # actually we write as bytes, so compute byte size
    byte_size = 4*6 + 256 + 4*(V*E + 3*E*H + 3*H*H + 3*H + H*C + C)
    out = struct.pack("<6i", magic, d, V, E, H, C)
    out += byte_to_idx.tobytes()
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += Uz.astype("<f4").tobytes()
    out += Ur.astype("<f4").tobytes()
    out += Uh.astype("<f4").tobytes()
    out += bz.astype("<f4").tobytes()
    out += br.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
    if len(out) != byte_size:
        raise RuntimeError(f"Weight size mismatch: {len(out)} vs {byte_size}")
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* GRU sequence model inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x31555247) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 65 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // validate total size
    long expected = 24 + 256 + 4L*(V*E + 3L*E*H + 3L*H*H + 3L*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const unsigned char *map = wb + 24;
    const float *emb = (const float *)(wb + 24 + 256);
    const float *Wz = emb + V*E;
    const float *Wr = Wz + E*H;
    const float *Wh = Wr + E*H;
    const float *Uz = Wh + E*H;
    const float *Ur = Uz + H*H;
    const float *Uh = Ur + H*H;
    const float *bz = Uh + H*H;
    const float *br = bz + H;
    const float *bh = br + H;
    const float *Wout = bh + H;
    const float *bout = Wout + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            uint8_t idx = map[xi[step]];
            if (idx >= V) { fprintf(stderr, "unknown byte %d at item %ld step %d\n", xi[step], i, step); return 3; }
            const float *e = emb + idx * E;
            // x_emb = e
            for (int j = 0; j < E; j++) x_emb[j] = e[j];
            // z = sigmoid(x_emb Wz + h Uz + bz)
            for (int u = 0; u < H; u++) {
                float sum = bz[u];
                for (int j = 0; j < E; j++) sum += x_emb[j] * Wz[j*H + u];
                for (int v = 0; v < H; v++) sum += h[v] * Uz[v*H + u];
                z[u] = sigmoid(sum);
            }
            // r = sigmoid(x_emb Wr + h Ur + br)
            for (int u = 0; u < H; u++) {
                float sum = br[u];
                for (int j = 0; j < E; j++) sum += x_emb[j] * Wr[j*H + u];
                for (int v = 0; v < H; v++) sum += h[v] * Ur[v*H + u];
                r[u] = sigmoid(sum);
            }
            // h_tilde = tanh(x_emb Wh + (r*h) Uh + bh)
            for (int u = 0; u < H; u++) {
                float sum = bh[u];
                for (int j = 0; j < E; j++) sum += x_emb[j] * Wh[j*H + u];
                for (int v = 0; v < H; v++) sum += r[v] * h[v] * Uh[v*H + u];
                h_tilde[u] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int u = 0; u < H; u++) h_new[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int u = 0; u < H; u++) sum += h[u] * Wout[u*C + c];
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