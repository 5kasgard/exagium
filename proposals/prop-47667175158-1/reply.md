```hypothesis
A small GRU with shared character embeddings captures sequential dependencies better than fixed-order n-grams.
The 16-byte context is a short sequence; a recurrent model with a 64-unit hidden state and 32-dim embeddings
has ~25k parameters, fitting in cache for fast inference. It should beat Kneser-Ney (0.5157) on dev accuracy.
If dev accuracy stays below 0.51, the model is too weak or the data too limited for RNNs to outperform smoothed n-grams.
```

```python
"""GRU family for next-character prediction: shared embeddings + GRU + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights format: magic 0x47525531, E, H, C, uint8[256] byte->class map,
float32 arrays: emb[65,E], Wz[E+H,H], Wr[E+H,H], Wh[E+H,H], bz[H], br[H], bh[H], Wout[H,C], bout[C]."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dim
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]          # 16
    # byte value -> class index (0..64), 255 for unknown
    byte2class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte2class[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)   # already class indices 0..64
    # map input bytes to class indices
    X = byte2class[X_bytes].astype(np.int32)    # (N,16) values 0..64
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    emb = (rng.normal(0, 0.01, (65, E))).astype(np.float32)
    # GRU weights: concatenated [x; h] -> (E+H) x 3H for z,r,h_tilde
    Wz = (rng.normal(0, math.sqrt(2.0/(E+H)), (E+H, H))).astype(np.float32)
    Wr = (rng.normal(0, math.sqrt(2.0/(E+H)), (E+H, H))).astype(np.float32)
    Wh = (rng.normal(0, math.sqrt(2.0/(E+H)), (E+H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    Wout = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_idx, h0=None):
        """x_idx: (B,16) int32, returns logits (B,C), final h (B,H)"""
        B = x_idx.shape[0]
        h = np.zeros((B, H), np.float32) if h0 is None else h0
        for step in range(d):
            e = emb[x_idx[:, step]]                 # (B,E)
            cat = np.concatenate([e, h], axis=1)    # (B, E+H)
            z = sigmoid(cat @ Wz + bz)
            r = sigmoid(cat @ Wr + br)
            cat_r = np.concatenate([e, r * h], axis=1)
            h_tilde = np.tanh(cat_r @ Wh + bh)
            h = (1 - z) * h + z * h_tilde
        logits = h @ Wout + bout
        return logits, h

    def loss_grad(logits, y_idx):
        """logits (B,C), y_idx (B,) -> loss scalar, dlogits (B,C)"""
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_idx] + 1e-12).mean()
        dlogits = probs.copy()
        dlogits[np.arange(B), y_idx] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward_batch(x_idx, dlogits, h_final):
        """Backprop through time for one batch. Returns grads for all params."""
        B = x_idx.shape[0]
        # We need to recompute forward pass storing intermediate values
        h_seq = np.zeros((d+1, B, H), np.float32)
        e_seq = np.zeros((d, B, E), np.float32)
        cat_seq = np.zeros((d, B, E+H), np.float32)
        z_seq = np.zeros((d, B, H), np.float32)
        r_seq = np.zeros((d, B, H), np.float32)
        h_tilde_seq = np.zeros((d, B, H), np.float32)
        cat_r_seq = np.zeros((d, B, E+H), np.float32)

        h = np.zeros((B, H), np.float32)
        for step in range(d):
            e = emb[x_idx[:, step]]
            e_seq[step] = e
            cat = np.concatenate([e, h], axis=1)
            cat_seq[step] = cat
            z = sigmoid(cat @ Wz + bz)
            z_seq[step] = z
            r = sigmoid(cat @ Wr + br)
            r_seq[step] = r
            cat_r = np.concatenate([e, r * h], axis=1)
            cat_r_seq[step] = cat_r
            h_tilde = np.tanh(cat_r @ Wh + bh)
            h_tilde_seq[step] = h_tilde
            h = (1 - z) * h + z * h_tilde
            h_seq[step+1] = h

        # gradients
        demb = np.zeros_like(emb)
        dWz = np.zeros_like(Wz)
        dWr = np.zeros_like(Wr)
        dWh = np.zeros_like(Wh)
        dbz = np.zeros_like(bz)
        dbr = np.zeros_like(br)
        dbh = np.zeros_like(bh)
        dWout = np.zeros_like(Wout)
        dbout = np.zeros_like(bout)

        # output layer grads
        dh_next = dlogits @ Wout.T                       # (B,H)
        dWout = h_seq[d].T @ dlogits
        dbout = dlogits.sum(axis=0)

        # backprop through time
        for step in reversed(range(d)):
            # dh from next step + output layer (only at last step, already added)
            h = h_seq[step+1]
            h_prev = h_seq[step]
            z = z_seq[step]
            r = r_seq[step]
            h_tilde = h_tilde_seq[step]
            cat = cat_seq[step]
            cat_r = cat_r_seq[step]
            e = e_seq[step]

            # dh = dh_next (from above) + dh from next time step (already in dh_next)
            # gradient wrt h_tilde
            dh_tilde = dh_next * z
            # gradient wrt z
            dz = dh_next * (h_tilde - h_prev)
            # gradient wrt r
            dr = np.zeros_like(r)
            # gradient wrt h_prev
            dh_prev = dh_next * (1 - z)

            # backprop through h_tilde = tanh(cat_r @ Wh + bh)
            dtanh = dh_tilde * (1 - h_tilde**2)
            dWh += cat_r.T @ dtanh
            dbh += dtanh.sum(axis=0)
            dcat_r = dtanh @ Wh.T
            # split dcat_r into de and d(r*h_prev)
            de_from_h_tilde = dcat_r[:, :E]
            d_rh = dcat_r[:, E:]
            # d(r*h_prev) = r * dh_prev_part + h_prev * dr
            dh_prev += d_rh * r
            dr += (d_rh * h_prev).sum(axis=1)  # wait, d_rh is (B,H), h_prev is (B,H) -> elementwise product, sum over H? No, dr is (B,H), d_rh is (B,H), h_prev is (B,H). dr += d_rh * h_prev
            dr += d_rh * h_prev

            # backprop through z = sigmoid(cat @ Wz + bz)
            dz_sig = dz * z * (1 - z)
            dWz += cat.T @ dz_sig
            dbz += dz_sig.sum(axis=0)
            dcat_z = dz_sig @ Wz.T

            # backprop through r = sigmoid(cat @ Wr + br)
            dr_sig = dr * r * (1 - r)
            dWr += cat.T @ dr_sig
            dbr += dr_sig.sum(axis=0)
            dcat_r_sig = dr_sig @ Wr.T

            # total dcat = dcat_z + dcat_r_sig + de_from_h_tilde (but de_from_h_tilde only for e part)
            dcat = dcat_z + dcat_r_sig
            # add de_from_h_tilde to the e part of dcat
            dcat[:, :E] += de_from_h_tilde

            # split dcat into de and dh_prev2
            de = dcat[:, :E]
            dh_prev += dcat[:, E:]

            # accumulate embedding grads
            np.add.at(demb, x_idx[:, step], de)

            dh_next = dh_prev

        grads = [demb, dWz, dWr, dWh, dbz, dbr, dbh, dWout, dbout]
        # L2 regularization
        for i, p in enumerate(params):
            grads[i] += L2 * p
        return grads

    # training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            logits, h_final = forward_batch(xb)
            loss, dlogits = loss_grad(logits, yb)
            grads = backward_batch(xb, dlogits, h_final)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5I", magic, E, H, C, 0)  # last 0 reserved
    # byte2class map (256 bytes)
    mapping_bytes = byte2class.tobytes()
    # float32 arrays in fixed order
    arrays = [emb, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + mapping_bytes + body)


if __name__ == "__main__":
    main()
```

```c
/* GRU inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (raw ASCII). Output record: 1 byte (class index 0..64). */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)w;
    if (hdr[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hdr[1], H = hdr[2], C = hdr[3];
    if (C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    unsigned char *map = w + 20;
    float *p = (float *)(w + 20 + 256);
    long expected = 20 + 256 + 4L * (65*E + (E+H)*H*3 + H*3 + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *emb = p; p += 65*E;
    float *Wz = p; p += (E+H)*H;
    float *Wr = p; p += (E+H)*H;
    float *Wh = p; p += (E+H)*H;
    float *bz = p; p += H;
    float *br = p; p += H;
    float *bh = p; p += H;
    float *Wout = p; p += H*C;
    float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *cat = malloc((E+H) * sizeof(float));
    float *cat_r = malloc((E+H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            int cls = map[xi[step]];
            if (cls == 255) cls = 0;               // fallback, should not happen
            float *e = emb + cls * E;
            // cat = [e; h]
            memcpy(cat, e, E * sizeof(float));
            memcpy(cat + E, h, H * sizeof(float));
            // z = sigmoid(cat @ Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += cat[k2] * Wz[k2*H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(cat @ Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += cat[k2] * Wr[k2*H + j];
                r[j] = sigmoid(sum);
            }
            // cat_r = [e; r*h]
            memcpy(cat_r, e, E * sizeof(float));
            for (int j = 0; j < H; j++) cat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(cat_r @ Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += cat_r[k2] * Wh[k2*H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1 - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // logits = h @ Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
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