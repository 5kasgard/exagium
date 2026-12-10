```hypothesis
Family: label-gru (GRU with embeddings). A small GRU can model sequential dependencies in the 16-byte context better than n-gram models, capturing long-range patterns in Shakespeare text. With embedding size 32 and hidden size 64, it has ~50k parameters, fits in cache, and should exceed 0.5157 dev accuracy. Failure would be if dev accuracy <= 0.5157 or inference cost > 10x label-linear.
```

```python
"""label-gru: GRU with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: byte->class_index (0..64), embedding (65xE), GRU (E->H), linear (H->65).
Exported weights: magic 0x47525531, d, E, H, C, byte_to_class[256], then row-major float32 arrays."""
import json, math, struct, sys

import numpy as np

E, H = 32, 64
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-5, 64, 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    # mapping from byte value to class index
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # convert to class indices
    X = byte_to_class[X_bytes]
    y = byte_to_class[y_bytes]
    # sanity
    assert np.all(X < C) and np.all(y < C)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # init weights
    scale = math.sqrt(3.0 / E)
    emb = rng.uniform(-scale, scale, (C, E)).astype(np.float32)
    # GRU weights: input (E, 3H), hidden (H, 3H), biases (6H)
    W_ir = rng.uniform(-scale, scale, (E, H)).astype(np.float32)
    W_iz = rng.uniform(-scale, scale, (E, H)).astype(np.float32)
    W_ih = rng.uniform(-scale, scale, (E, H)).astype(np.float32)
    W_hr = rng.uniform(-scale, scale, (H, H)).astype(np.float32)
    W_hz = rng.uniform(-scale, scale, (H, H)).astype(np.float32)
    W_hh = rng.uniform(-scale, scale, (H, H)).astype(np.float32)
    b_ir = np.zeros(H, np.float32); b_iz = np.zeros(H, np.float32); b_ih = np.zeros(H, np.float32)
    b_hr = np.zeros(H, np.float32); b_hz = np.zeros(H, np.float32); b_hh = np.zeros(H, np.float32)
    # output layer
    W_out = rng.uniform(-scale, scale, (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_ir, W_iz, W_ih, W_hr, W_hz, W_hh,
              b_ir, b_iz, b_ih, b_hr, b_hz, b_hh, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_idx):
        # batch_idx: (B, d) class indices
        B = batch_idx.shape[0]
        h = np.zeros((B, H), np.float32)
        for t in range(d):
            x = emb[batch_idx[:, t]]  # (B, E)
            r = sigmoid(x @ W_ir + h @ W_hr + b_ir + b_hr)
            z = sigmoid(x @ W_iz + h @ W_hz + b_iz + b_hz)
            n = np.tanh(x @ W_ih + b_ih + r * (h @ W_hh + b_hh))
            h = (1 - z) * n + z * h
        logits = h @ W_out + b_out  # (B, C)
        return logits, h

    def loss_grad(logits, targets):
        # logits (B, C), targets (B,)
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), targets] -= 1.0
        probs /= B
        return probs  # dL/dlogits

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h = forward(xb)
            dlogits = loss_grad(logits, yb).astype(np.float32)

            # backward
            dW_out = h.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T

            # GRU backward through time
            dW_ir = dW_iz = dW_ih = np.zeros((E, H), np.float32)
            dW_hr = dW_hz = dW_hh = np.zeros((H, H), np.float32)
            db_ir = db_iz = db_ih = np.zeros(H, np.float32)
            db_hr = db_hz = db_hh = np.zeros(H, np.float32)
            demb = np.zeros((C, E), np.float32)

            # we need to store intermediate values for each timestep
            # recompute forward storing intermediates
            hs = np.zeros((BATCH, d+1, H), np.float32)
            rs = np.zeros((BATCH, d, H), np.float32)
            zs = np.zeros((BATCH, d, H), np.float32)
            ns = np.zeros((BATCH, d, H), np.float32)
            xs = np.zeros((BATCH, d, E), np.float32)
            h_prev = np.zeros((BATCH, H), np.float32)
            for t_step in range(d):
                x = emb[xb[:, t_step]]
                xs[:, t_step] = x
                r = sigmoid(x @ W_ir + h_prev @ W_hr + b_ir + b_hr)
                z = sigmoid(x @ W_iz + h_prev @ W_hz + b_iz + b_hz)
                n_val = np.tanh(x @ W_ih + b_ih + r * (h_prev @ W_hh + b_hh))
                h_cur = (1 - z) * n_val + z * h_prev
                hs[:, t_step] = h_prev
                rs[:, t_step] = r
                zs[:, t_step] = z
                ns[:, t_step] = n_val
                h_prev = h_cur
            hs[:, d] = h_prev

            dh_next = dh
            for t_step in reversed(range(d)):
                h_prev = hs[:, t_step]
                r = rs[:, t_step]
                z = zs[:, t_step]
                n_val = ns[:, t_step]
                x = xs[:, t_step]

                # dh_cur = dh_next
                dn = dh_next * (1 - z)
                dz = dh_next * (h_prev - n_val)
                dr = dn * (h_prev @ W_hh + b_hh)
                dh_prev = dh_next * z

                # gradients for n = tanh(...)
                dn_pre = dn * (1 - n_val**2)
                # gradients for z = sigmoid(...)
                dz_pre = dz * z * (1 - z)
                # gradients for r = sigmoid(...)
                dr_pre = dr * r * (1 - r)

                # accumulate parameter gradients
                dW_ih += x.T @ dn_pre
                db_ih += dn_pre.sum(axis=0)
                demb[xb[:, t_step]] += dn_pre @ W_ih.T

                dW_iz += x.T @ dz_pre
                db_iz += dz_pre.sum(axis=0)
                demb[xb[:, t_step]] += dz_pre @ W_iz.T

                dW_ir += x.T @ dr_pre
                db_ir += dr_pre.sum(axis=0)
                demb[xb[:, t_step]] += dr_pre @ W_ir.T

                dW_hh += h_prev.T @ (dr_pre * r)
                db_hh += (dr_pre * r).sum(axis=0)
                dh_prev += (dr_pre * r) @ W_hh.T

                dW_hz += h_prev.T @ dz_pre
                db_hz += dz_pre.sum(axis=0)
                dh_prev += dz_pre @ W_hz.T

                dW_hr += h_prev.T @ dr_pre
                db_hr += dr_pre.sum(axis=0)
                dh_prev += dr_pre @ W_hr.T

                dh_next = dh_prev

            # add L2
            dW_ir += L2 * W_ir; dW_iz += L2 * W_iz; dW_ih += L2 * W_ih
            dW_hr += L2 * W_hr; dW_hz += L2 * W_hz; dW_hh += L2 * W_hh

            grads = [demb, dW_ir, dW_iz, dW_ih, dW_hr, dW_hz, dW_hh,
                     db_ir, db_iz, db_ih, db_hr, db_hz, db_hh, dW_out, db_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, E, H, C)
    out = bytearray(header)
    out += byte_to_class.tobytes()
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: d bytes (raw). Output record: 1 byte (class index).
 * Weights format: see train.py. */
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
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C != 65) { fprintf(stderr, "unexpected classes %d\n", C); return 3; }
    unsigned char *byte_to_class = w + 20;
    const float *emb = (const float *)(byte_to_class + 256);
    const float *W_ir = emb + 65 * E;
    const float *W_iz = W_ir + E * H;
    const float *W_ih = W_iz + E * H;
    const float *W_hr = W_ih + E * H;
    const float *W_hz = W_hr + H * H;
    const float *W_hh = W_hz + H * H;
    const float *b_ir = W_hh + H * H;
    const float *b_iz = b_ir + H;
    const float *b_ih = b_iz + H;
    const float *b_hr = b_ih + H;
    const float *b_hz = b_hr + H;
    const float *b_hh = b_hz + H;
    const float *W_out = b_hh + H;
    const float *b_out = W_out + H * C;
    long expected = 20 + 256 + 4L * (65*E + 3L*E*H + 3L*H*H + 6L*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            int cls = byte_to_class[xi[t]];
            if (cls == 255) cls = 0; // fallback, should not happen
            const float *e = emb + cls * E;
            // GRU step
            for (int j = 0; j < H; j++) {
                float sum_r = b_ir[j] + b_hr[j];
                float sum_z = b_iz[j] + b_hz[j];
                float sum_n = b_ih[j] + b_hh[j];
                for (int k2 = 0; k2 < E; k2++) {
                    sum_r += e[k2] * W_ir[k2 * H + j];
                    sum_z += e[k2] * W_iz[k2 * H + j];
                    sum_n += e[k2] * W_ih[k2 * H + j];
                }
                for (int k2 = 0; k2 < H; k2++) {
                    sum_r += h[k2] * W_hr[k2 * H + j];
                    sum_z += h[k2] * W_hz[k2 * H + j];
                    sum_n += h[k2] * W_hh[k2 * H + j];
                }
                r[j] = sigmoid(sum_r);
                z[j] = sigmoid(sum_z);
                n[j] = tanh_f(sum_n);
            }
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * n[j] + z[j] * h[j];
            }
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```