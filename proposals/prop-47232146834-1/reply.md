```hypothesis
A small GRU with character embeddings processes the 16-byte context sequentially, capturing longer-range dependencies and generalization across similar contexts better than fixed-order n-grams. With 64-dimensional embeddings and hidden state, it should exceed the 0.5157 accuracy of interpolated Kneser-Ney. Failure would indicate insufficient capacity or that the 16-byte window lacks longer-range signal.
```
```python
"""GRU family for next-character prediction: 16-byte context -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Embedding(256,64) -> GRU(64) -> Linear(64,65). Adam lr=3e-3, L2=1e-4, batch=64, epochs=10.
Deterministic (seed=1), single thread. Exports float32 weights in custom binary format."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 64
HIDDEN = 64
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 10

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
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    emb = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Wz  = (rng.uniform(-1, 1, (EMBED_DIM, HIDDEN)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
    Uz  = (rng.uniform(-1, 1, (HIDDEN, HIDDEN)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    bz  = np.zeros(HIDDEN, np.float32)
    Wr  = (rng.uniform(-1, 1, (EMBED_DIM, HIDDEN)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
    Ur  = (rng.uniform(-1, 1, (HIDDEN, HIDDEN)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    br  = np.zeros(HIDDEN, np.float32)
    Wh  = (rng.uniform(-1, 1, (EMBED_DIM, HIDDEN)) * math.sqrt(6.0 / EMBED_DIM)).astype(np.float32)
    Uh  = (rng.uniform(-1, 1, (HIDDEN, HIDDEN)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    bh  = np.zeros(HIDDEN, np.float32)
    Wout = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, HIDDEN), np.float32)
            caches = []
            for step in range(d):
                x_emb = emb[xb[:, step]]                     # (B, E)
                z_pre = x_emb @ Wz + h @ Uz + bz
                z = sigmoid(z_pre)
                r_pre = x_emb @ Wr + h @ Ur + br
                r = sigmoid(r_pre)
                h_tilde_pre = x_emb @ Wh + (r * h) @ Uh + bh
                h_tilde = np.tanh(h_tilde_pre)
                h_new = (1 - z) * h + z * h_tilde
                caches.append((x_emb, h, z, r, h_tilde, z_pre, r_pre, h_tilde_pre))
                h = h_new
            logits = h @ Wout + bout                         # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                          # (B, C)

            # Gradients
            grad_Wout = h.T @ grad_logits + L2 * Wout
            grad_bout = grad_logits.sum(axis=0)
            grad_h = grad_logits @ Wout.T

            grads = [np.zeros_like(p) for p in params]
            grads[10] = grad_Wout
            grads[11] = grad_bout

            # Backprop through time
            for step in reversed(range(d)):
                x_emb, h_prev, z, r, h_tilde, z_pre, r_pre, h_tilde_pre = caches[step]
                # grad_h_new = grad_h (from next step) + grad from output if last step? Already added.
                # h_new = (1-z)*h_prev + z*h_tilde
                grad_z = grad_h * (h_tilde - h_prev)
                grad_h_tilde = grad_h * z
                grad_h_prev = grad_h * (1 - z)

                # z = sigmoid(z_pre)
                grad_z_pre = grad_z * z * (1 - z)
                # r = sigmoid(r_pre)
                grad_r_pre = (grad_h_tilde * (1 - h_tilde**2) @ Uh.T) * (r * (1 - r)) * h_prev
                # h_tilde = tanh(h_tilde_pre)
                grad_h_tilde_pre = grad_h_tilde * (1 - h_tilde**2)

                # Accumulate parameter gradients
                grads[1] += x_emb.T @ grad_z_pre + L2 * Wz   # Wz
                grads[2] += h_prev.T @ grad_z_pre + L2 * Uz  # Uz
                grads[3] += grad_z_pre.sum(axis=0)           # bz
                grads[4] += x_emb.T @ grad_r_pre + L2 * Wr   # Wr
                grads[5] += h_prev.T @ grad_r_pre + L2 * Ur  # Ur
                grads[6] += grad_r_pre.sum(axis=0)           # br
                grads[7] += x_emb.T @ grad_h_tilde_pre + L2 * Wh # Wh
                grads[8] += (r * h_prev).T @ grad_h_tilde_pre + L2 * Uh # Uh
                grads[9] += grad_h_tilde_pre.sum(axis=0)           # bh
                grads[0][xb[:, step]] += grad_z_pre @ Wz.T + grad_r_pre @ Wr.T + grad_h_tilde_pre @ Wh.T # emb

                grad_h = grad_h_prev + grad_z_pre @ Uz.T + grad_r_pre @ Ur.T + (r * grad_h_tilde_pre) @ Uh.T

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN, C)
    # Order: emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout
    arrays = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* GRU inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 20;
    expected += 256 * E;           // emb
    expected += 3 * (E*H + H*H + H); // three gates
    expected += H * C + C;         // output
    expected *= 4;                 // float32
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));
            // z = sigmoid(x_emb*Wz + h*Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wz[k*H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Uz[k*H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_emb*Wr + h*Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wr[k*H + j];
                for (int k = 0; k < H; k++) sum += h[k] * Ur[k*H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_emb*Wh + (r*h)*Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * Wh[k*H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h[k] * Uh[k*H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // logits = h*Wout + bout
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```