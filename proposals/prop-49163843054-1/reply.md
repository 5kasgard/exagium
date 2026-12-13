```hypothesis
Family: label-gru (GRU with character embeddings). Why: GRUs model sequential dependencies in the 16-byte context better than fixed-window feedforward or n-gram models, and learned embeddings generalize across contexts. With 32-dim embeddings and 128 hidden units, the model has ~72k parameters, enough to capture patterns in tinyshakespeare without severe overfitting on 24k training examples. Adam with weight decay provides stable training. Failure sign: dev accuracy <= 0.5157 (Kneser-Ney baseline) or inference cost > 2x label-gbdt.
```

```python
"""label-gru: GRU with character embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 32
HIDDEN_SIZE = 128
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x47525531  # "GRU1" little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier_uniform(shape, rng):
    fan_in, fan_out = shape[0], shape[1]
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, shape).astype(np.float32)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # initialize parameters
    E = EMBED_DIM
    H = HIDDEN_SIZE
    # embedding: [C, E]
    emb = xavier_uniform((C, E), rng)
    # GRU weights: [E, H] and [H, H] for z, r, h
    Wz = xavier_uniform((E, H), rng); Uz = xavier_uniform((H, H), rng); bz = np.zeros(H, np.float32)
    Wr = xavier_uniform((E, H), rng); Ur = xavier_uniform((H, H), rng); br = np.zeros(H, np.float32)
    Wh = xavier_uniform((E, H), rng); Uh = xavier_uniform((H, H), rng); bh = np.zeros(H, np.float32)
    # output: [H, C]
    Wo = xavier_uniform((H, C), rng); bo = np.zeros(C, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward pass - store intermediates for BPTT
            x_emb = emb[xb]      # (B, d, E)
            h = np.zeros((B, H), np.float32)
            # arrays to store per time step: (d, B, H)
            zs = np.zeros((d, B, H), np.float32)
            rs = np.zeros((d, B, H), np.float32)
            h_tildes = np.zeros((d, B, H), np.float32)
            hs = np.zeros((d, B, H), np.float32)
            for step in range(d):
                x_t = x_emb[:, step, :]          # (B, E)
                z = sigmoid(x_t @ Wz + h @ Uz + bz)
                r = sigmoid(x_t @ Wr + h @ Ur + br)
                h_tilde = np.tanh(x_t @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_tilde
                zs[step] = z; rs[step] = r; h_tildes[step] = h_tilde; hs[step] = h

            logits = h @ Wo + bo                 # (B, C)
            probs = softmax(logits)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B              # (B, C)

            # gradients
            g_emb = np.zeros_like(emb)
            g_Wz = np.zeros_like(Wz); g_Uz = np.zeros_like(Uz); g_bz = np.zeros_like(bz)
            g_Wr = np.zeros_like(Wr); g_Ur = np.zeros_like(Ur); g_br = np.zeros_like(br)
            g_Wh = np.zeros_like(Wh); g_Uh = np.zeros_like(Uh); g_bh = np.zeros_like(bh)
            g_Wo = np.zeros_like(Wo); g_bo = np.zeros_like(bo)

            # output gradients
            g_Wo = hs[-1].T @ grad_logits
            g_bo = grad_logits.sum(axis=0)
            dh_next = grad_logits @ Wo.T         # (B, H)

            # backprop through time
            dh = dh_next
            for step in reversed(range(d)):
                h_t = hs[step]
                h_prev = hs[step-1] if step > 0 else np.zeros((B, H), np.float32)
                z_t = zs[step]
                r_t = rs[step]
                h_tilde_t = h_tildes[step]
                x_t = x_emb[:, step, :]

                # h_t = (1-z)*h_prev + z*h_tilde
                dh_prev = dh * (1 - z_t)
                dz = dh * (h_tilde_t - h_prev)
                dh_tilde = dh * z_t

                # h_tilde = tanh(x_t@Wh + (r*h_prev)@Uh + bh)
                da_h = dh_tilde * (1 - h_tilde_t * h_tilde_t)
                g_Wh += x_t.T @ da_h
                g_Uh += (r_t * h_prev).T @ da_h
                g_bh += da_h.sum(axis=0)
                dx_t = da_h @ Wh.T
                d_rhprev = da_h @ Uh.T
                dr_t = d_rhprev * h_prev
                dh_prev += d_rhprev * r_t

                # z = sigmoid(x_t@Wz + h_prev@Uz + bz)
                da_z = dz * z_t * (1 - z_t)
                g_Wz += x_t.T @ da_z
                g_Uz += h_prev.T @ da_z
                g_bz += da_z.sum(axis=0)
                dx_t += da_z @ Wz.T
                dh_prev += da_z @ Uz.T

                # r = sigmoid(x_t@Wr + h_prev@Ur + br)
                da_r = dr_t * r_t * (1 - r_t)
                g_Wr += x_t.T @ da_r
                g_Ur += h_prev.T @ da_r
                g_br += da_r.sum(axis=0)
                dx_t += da_r @ Wr.T
                dh_prev += da_r @ Ur.T

                # accumulate embedding gradients
                # dx_t is (B, E); xb[:, step] are indices (B,)
                np.add.at(g_emb, xb[:, step], dx_t)

                dh = dh_prev

            # L2 regularization gradients (only on weight matrices, not biases)
            for p, g in [(emb, g_emb), (Wz, g_Wz), (Uz, g_Uz), (Wr, g_Wr), (Ur, g_Ur),
                         (Wh, g_Wh), (Uh, g_Uh), (Wo, g_Wo)]:
                g += 2 * L2 * p

            grads = [g_emb, g_Wz, g_Uz, g_bz, g_Wr, g_Ur, g_br, g_Wh, g_Uh, g_bh, g_Wo, g_bo]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights.bin
    # layout: magic, d, C, E, H, then float32 arrays in order:
    # emb [C, E], Wz [E, H], Uz [H, H], bz [H], Wr [E, H], Ur [H, H], br [H],
    # Wh [E, H], Uh [H, H], bh [H], Wo [H, C], bo [C]
    header = struct.pack("<5i", MAGIC, d, C, E, H)
    arrays = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], H = hd[4];
    if (d != 16 || C != 65 || E != 32 || H != 128) {
        fprintf(stderr, "bad weights: unexpected dims %d %d %d %d\n", d, C, E, H); return 3;
    }
    // expected size: header 20 bytes + floats
    long expected = 20
        + (long)C * E * 4
        + (long)E * H * 4 + (long)H * H * 4 + (long)H * 4
        + (long)E * H * 4 + (long)H * H * 4 + (long)H * 4
        + (long)E * H * 4 + (long)H * H * 4 + (long)H * 4
        + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *emb = p; p += C * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *z = (float *)malloc(H * sizeof(float));
    float *r = (float *)malloc(H * sizeof(float));
    float *h_tilde = (float *)malloc(H * sizeof(float));
    float *x_emb = (float *)malloc(E * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embed
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * Wz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Uz[k2 * H + j];
                z[j] = sigmoid_f(sum);
            }
            // r = sigmoid(x_emb @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * Wr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Ur[k2 * H + j];
                r[j] = sigmoid_f(sum);
            }
            // h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * Wh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * Uh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ Wo + bo
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * C + c];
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