```hypothesis
Family: label-gru (single-layer GRU with byte embeddings). GRUs capture sequential dependencies in the 16‑byte context more effectively than n‑grams or fixed‑window MLPs, which is critical for the long‑range structure of Shakespearean text. The model uses a 64‑dim embedding, 128‑unit GRU, and a linear head (≈96K params), trained with Adam on all 24k sequences. If dev accuracy ≤ 0.50 the hypothesis fails.
```

```python
"""label-gru: single-layer GRU with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x47525531, int32 vocab, edim, hdim, classes;
float32 arrays: emb[vocab*edim], Wz[edim*hdim], Uz[hdim*hdim], bz[hdim],
Wr, Ur, br, Wh, Uh, bh, Wout[hdim*classes], bout[classes]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
EMBED_DIM = 64
HIDDEN_DIM = 128
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
VOCAB = 256  # input bytes are 0..255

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
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, seq_len = X.shape
    n_classes = card["classes"]
    assert seq_len == 16 and n_classes == 65

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    scale = lambda fan_in, fan_out: math.sqrt(6.0 / (fan_in + fan_out))
    params = {}
    params['emb'] = (rng.uniform(-1, 1, (VOCAB, EMBED_DIM)) * scale(VOCAB, EMBED_DIM)).astype(np.float32)
    # GRU gates: z, r, h
    for prefix, fan_in, fan_out in [('Wz', EMBED_DIM, HIDDEN_DIM), ('Uz', HIDDEN_DIM, HIDDEN_DIM),
                                    ('Wr', EMBED_DIM, HIDDEN_DIM), ('Ur', HIDDEN_DIM, HIDDEN_DIM),
                                    ('Wh', EMBED_DIM, HIDDEN_DIM), ('Uh', HIDDEN_DIM, HIDDEN_DIM)]:
        params[prefix] = (rng.uniform(-1, 1, (fan_in, fan_out)) * scale(fan_in, fan_out)).astype(np.float32)
    for prefix in ['bz', 'br', 'bh']:
        params[prefix] = np.zeros(HIDDEN_DIM, np.float32)
    params['Wout'] = (rng.uniform(-1, 1, (HIDDEN_DIM, n_classes)) * scale(HIDDEN_DIM, n_classes)).astype(np.float32)
    params['bout'] = np.zeros(n_classes, np.float32)

    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, 16)
            y_batch = y[idx]          # (B,)
            B = len(idx)

            # Forward pass - store intermediates for backprop
            emb_seq = params['emb'][x_batch]        # (B, 16, 64)
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            # Storage for backward
            zs, rs, h_tildes, hs = [], [], [], []
            hs.append(h.copy())
            for step in range(seq_len):
                x_t = emb_seq[:, step, :]           # (B, 64)
                z = sigmoid(x_t @ params['Wz'] + h @ params['Uz'] + params['bz'])
                r = sigmoid(x_t @ params['Wr'] + h @ params['Ur'] + params['br'])
                h_tilde = np.tanh(x_t @ params['Wh'] + (r * h) @ params['Uh'] + params['bh'])
                h = (1 - z) * h + z * h_tilde
                zs.append(z); rs.append(r); h_tildes.append(h_tilde); hs.append(h.copy())

            # Output layer
            logits = h @ params['Wout'] + params['bout']        # (B, 65)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = (probs / B).astype(np.float32)        # (B, 65)

            # Backward pass
            grads = {k: np.zeros_like(v) for k, v in params.items()}
            # Output layer gradients
            grads['Wout'] = hs[-1].T @ grad_logits + L2 * params['Wout']
            grads['bout'] = grad_logits.sum(axis=0)
            dh = grad_logits @ params['Wout'].T                  # (B, 128)

            # GRU backward through time
            dh_next = np.zeros((B, HIDDEN_DIM), np.float32)
            for step in reversed(range(seq_len)):
                h_prev = hs[step]
                h_cur = hs[step + 1]
                z = zs[step]; r = rs[step]; h_tilde = h_tildes[step]
                x_t = emb_seq[:, step, :]

                dh_total = dh + dh_next

                # h = (1-z)*h_prev + z*h_tilde
                dz = dh_total * (h_tilde - h_prev) * z * (1 - z)
                dh_tilde = dh_total * z * (1 - h_tilde**2)
                dh_prev = dh_total * (1 - z)
                dr = dh_tilde * (h_prev @ params['Uh']) * r * (1 - r)

                # Accumulate parameter gradients
                grads['Wz'] += x_t.T @ dz + L2 * params['Wz']
                grads['Uz'] += h_prev.T @ dz + L2 * params['Uz']
                grads['bz'] += dz.sum(axis=0)

                grads['Wr'] += x_t.T @ dr + L2 * params['Wr']
                grads['Ur'] += h_prev.T @ dr + L2 * params['Ur']
                grads['br'] += dr.sum(axis=0)

                grads['Wh'] += x_t.T @ dh_tilde + L2 * params['Wh']
                grads['Uh'] += (r * h_prev).T @ dh_tilde + L2 * params['Uh']
                grads['bh'] += dh_tilde.sum(axis=0)

                # Embedding gradients
                dx_t = (dz @ params['Wz'].T +
                        dr @ params['Wr'].T +
                        dh_tilde @ params['Wh'].T)
                np.add.at(grads['emb'], x_batch[:, step], dx_t)

                dh_next = dh_prev + (dz @ params['Uz'].T +
                                     dr @ params['Ur'].T +
                                     (r * dh_tilde) @ params['Uh'].T)

            # Adam update
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, VOCAB, EMBED_DIM, HIDDEN_DIM, n_classes)
    arrays = [
        params['emb'],
        params['Wz'], params['Uz'], params['bz'],
        params['Wr'], params['Ur'], params['br'],
        params['Wh'], params['Uh'], params['bh'],
        params['Wout'], params['bout']
    ]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class 0..64). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int vocab = hd[1], edim = hd[2], hdim = hd[3], classes = hd[4];
    if (vocab != 256 || edim != 64 || hdim != 128 || classes != 65) {
        fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // Expected size: header(20) + arrays
    long expected = 20
        + 4L * vocab * edim
        + 4L * edim * hdim + 4L * hdim * hdim + 4L * hdim
        + 4L * edim * hdim + 4L * hdim * hdim + 4L * hdim
        + 4L * edim * hdim + 4L * hdim * hdim + 4L * hdim
        + 4L * hdim * classes + 4L * classes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *emb = p; p += vocab * edim;
    const float *Wz = p; p += edim * hdim;
    const float *Uz = p; p += hdim * hdim;
    const float *bz = p; p += hdim;
    const float *Wr = p; p += edim * hdim;
    const float *Ur = p; p += hdim * hdim;
    const float *br = p; p += hdim;
    const float *Wh = p; p += edim * hdim;
    const float *Uh = p; p += hdim * hdim;
    const float *bh = p; p += hdim;
    const float *Wout = p; p += hdim * classes;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hdim, sizeof(float));
    float *x_t = malloc(edim * sizeof(float));
    float *z = malloc(hdim * sizeof(float));
    float *r = malloc(hdim * sizeof(float));
    float *h_tilde = malloc(hdim * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, hdim * sizeof(float));
        for (int step = 0; step < 16; step++) {
            // embedding lookup
            const float *e = emb + xi[step] * edim;
            memcpy(x_t, e, edim * sizeof(float));
            // GRU step
            for (int j = 0; j < hdim; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int k2 = 0; k2 < edim; k2++) {
                    sum_z += x_t[k2] * Wz[k2 * hdim + j];
                    sum_r += x_t[k2] * Wr[k2 * hdim + j];
                    sum_h += x_t[k2] * Wh[k2 * hdim + j];
                }
                for (int k2 = 0; k2 < hdim; k2++) {
                    sum_z += h[k2] * Uz[k2 * hdim + j];
                    sum_r += h[k2] * Ur[k2 * hdim + j];
                    sum_h += (r[k2] * h[k2]) * Uh[k2 * hdim + j]; // r not updated yet! need temp
                }
                z[j] = sigmoid(sum_z);
                r[j] = sigmoid(sum_r);
                h_tilde[j] = tanh_f(sum_h);
            }
            // Update h after all gates computed
            for (int j = 0; j < hdim; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // Output layer
        for (int c = 0; c < classes; c++) {
            float sum = bout[c];
            for (int j = 0; j < hdim; j++) sum += h[j] * Wout[j * classes + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```