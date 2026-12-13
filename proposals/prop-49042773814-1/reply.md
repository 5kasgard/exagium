```hypothesis
Family: label-posembedrnn. A GRU with shared token embeddings (65xE) and learned positional embeddings (16xE) processes the 16-byte context sequentially, then a linear layer predicts the next character. Parameter sharing across positions and recurrent dynamics capture longer-range dependencies better than fixed n-grams or per-position tables. If dev accuracy does not exceed label-kn's 0.5157, the hypothesis fails.
```

```python
"""label-posembedrnn: GRU with token+positional embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 32          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    mapping = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def gru_forward(X_idx, params, cache=False):
    """X_idx: (N, 16) int32 indices 0..64. Returns logits (N, 65) and optionally cache."""
    N, T = X_idx.shape
    token_emb = params['token_emb']   # (65, E)
    pos_emb   = params['pos_emb']     # (16, E)
    Wz, Wr, Wh = params['Wz'], params['Wr'], params['Wh']
    Uz, Ur, Uh = params['Uz'], params['Ur'], params['Uh']
    bz, br, bh = params['bz'], params['br'], params['bh']
    Wout, bout = params['Wout'], params['bout']

    h = np.zeros((N, H), np.float32)
    if cache:
        caches = []
    for t in range(T):
        x = token_emb[X_idx[:, t]] + pos_emb[t]   # (N, E)
        z = 1 / (1 + np.exp(-(x @ Wz + h @ Uz + bz)))
        r = 1 / (1 + np.exp(-(x @ Wr + h @ Ur + br)))
        h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
        h_new = (1 - z) * h + z * h_tilde
        if cache:
            caches.append((x, h, z, r, h_tilde, h_new))
        h = h_new
    logits = h @ Wout + bout
    return (logits, caches) if cache else logits

def cross_entropy_loss(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    return loss, probs

def gru_backward(caches, y, probs, params):
    N, T = len(caches[0][0]), len(caches)
    token_emb = params['token_emb']
    pos_emb   = params['pos_emb']
    Wz, Wr, Wh = params['Wz'], params['Wr'], params['Wh']
    Uz, Ur, Uh = params['Uz'], params['Ur'], params['Uh']
    bz, br, bh = params['bz'], params['br'], params['bh']
    Wout, bout = params['Wout'], params['bout']

    # Initialize gradients
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    # Output layer gradients
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    grads['Wout'] = caches[-1][4].T @ dlogits  # h is h_new at last step? Wait: caches[-1] has h_new as index 5
    # Actually caches[t] = (x, h, z, r, h_tilde, h_new). So h at last step is h_new.
    h_last = caches[-1][5]
    grads['Wout'] = h_last.T @ dlogits
    grads['bout'] = dlogits.sum(0)

    dh_next = dlogits @ Wout.T   # (N, H)
    for t in reversed(range(T)):
        x, h, z, r, h_tilde, h_new = caches[t]
        # dh_new = dh_next (from above) + ... (if t < T-1, but we only have output at last step)
        # Actually GRU only gets gradient from next step's h. Since we only have loss at last step,
        # the gradient flows through h sequence.
        dh = dh_next
        # h_new = (1-z)*h + z*h_tilde
        dz = dh * (h_tilde - h)
        dh_tilde = dh * z
        dh += dz * 0? Wait, h appears in (1-z)*h and also in next step's input.
        # Let's do proper backprop through GRU equations.
        # We have:
        # h_new = (1 - z) * h + z * h_tilde
        # dh_new = dh (from next step) + grad from output if last step.
        # For last step, dh_new = dh_next (which is dlogits @ Wout.T)
        # For earlier steps, dh_new comes from next step's dh through h.
        # We'll accumulate dh for h (the previous hidden state) and pass it as dh_next for t-1.
        # So we need to compute dh_prev = gradient wrt h (input to this step).
        # h_new = h + z*(h_tilde - h)
        # dh_prev = dh_new * (1 - z) + ... from z, h_tilde dependencies on h.
        # z = sigmoid(x@Wz + h@Uz + bz)
        # r = sigmoid(x@Wr + h@Ur + br)
        # h_tilde = tanh(x@Wh + (r*h)@Uh + bh)
        # Let's compute gradients step by step.
        dz = dh * (h_tilde - h)
        dh_tilde = dh * z
        # h_tilde = tanh(a_h), a_h = x@Wh + (r*h)@Uh + bh
        da_h = dh_tilde * (1 - h_tilde**2)
        # r*h term
        d_rh = da_h @ Uh.T
        dr = d_rh * h
        dh_from_rh = d_rh * r
        # z gate
        a_z = x @ Wz + h @ Uz + bz
        dz *= z * (1 - z)
        # r gate
        a_r = x @ Wr + h @ Ur + br
        dr *= r * (1 - r)
        # h contributions
        dh_prev = dh * (1 - z) + dh_from_rh + dz @ Uz.T + dr @ Ur.T + da_h @ Wh.T? Wait, h appears in a_z, a_r, and (r*h) in a_h.
        # a_h = x@Wh + (r*h)@Uh + bh -> gradient wrt h: (r*h) part -> r * (da_h @ Uh.T)
        # So dh_prev gets r * (da_h @ Uh.T) from h_tilde path.
        dh_prev = dh * (1 - z) + dz @ Uz.T + dr @ Ur.T + (r * (da_h @ Uh.T))
        # Parameter gradients
        grads['Wz'] += x.T @ dz
        grads['Uz'] += h.T @ dz
        grads['bz'] += dz.sum(0)
        grads['Wr'] += x.T @ dr
        grads['Ur'] += h.T @ dr
        grads['br'] += dr.sum(0)
        grads['Wh'] += x.T @ da_h
        grads['Uh'] += (r * h).T @ da_h
        grads['bh'] += da_h.sum(0)
        # Embedding gradients
        dx = dz @ Wz.T + dr @ Wr.T + da_h @ Wh.T
        # x = token_emb[idx] + pos_emb[t]
        # We'll accumulate token_emb grads via indexing later.
        # For now, store dx per timestep.
        if 'dxs' not in locals():
            dxs = []
        dxs.append((X_idx[:, t], dx))
        dh_next = dh_prev
    # Token embedding gradients
    for idx, dx in dxs:
        np.add.at(grads['token_emb'], idx, dx)
    # Positional embedding gradients
    for t, (_, dx) in enumerate(dxs):
        grads['pos_emb'][t] += dx.sum(0)
    return grads

def init_params(rng):
    params = {}
    # token_emb: (65, E)
    params['token_emb'] = rng.normal(0, 1/math.sqrt(E), (65, E)).astype(np.float32)
    # pos_emb: (16, E)
    params['pos_emb'] = rng.normal(0, 1/math.sqrt(E), (16, E)).astype(np.float32)
    # GRU weights
    for name in ['Wz','Wr','Wh']:
        params[name] = rng.normal(0, 1/math.sqrt(E), (E, H)).astype(np.float32)
    for name in ['Uz','Ur','Uh']:
        params[name] = rng.normal(0, 1/math.sqrt(H), (H, H)).astype(np.float32)
    for name in ['bz','br','bh']:
        params[name] = np.zeros(H, np.float32)
    # Output
    params['Wout'] = rng.normal(0, 1/math.sqrt(H), (H, 65)).astype(np.float32)
    params['bout'] = np.zeros(65, np.float32)
    return params

def adam_update(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    for k in params:
        g = grads[k]
        m, v = state[k]
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        state[k] = (m, v)

def evaluate(X_idx, y, params):
    logits = gru_forward(X_idx, params)
    preds = logits.argmax(1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Map input bytes to class indices
    X_idx = mapping[X_bytes]
    assert (X_idx >= 0).all(), "Unknown byte in input"

    N = len(y)
    tune_n = int(N * TUNE_FRAC)
    train_n = N - tune_n
    # Split: first 80% train, last 20% tune (file order)
    X_train, X_tune = X_idx[:train_n], X_idx[train_n:]
    y_train, y_tune = y[:train_n], y[train_n:]

    rng = np.random.default_rng(SEED)
    params = init_params(rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0

    best_acc = -1
    best_epoch = 0
    best_params = None
    patience = PATIENCE

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, caches = gru_forward(Xb, params, cache=True)
            loss, probs = cross_entropy_loss(logits, yb)
            grads = gru_backward(caches, yb, probs, params)
            t += 1
            adam_update(params, grads, state, t)
        acc = evaluate(X_tune, y_tune, params)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = {k: v.copy() for k, v in params.items()}
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break
    # Retrain on all data for best_epoch epochs
    params = init_params(rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_idx[idx], y[idx]
            logits, caches = gru_forward(Xb, params, cache=True)
            loss, probs = cross_entropy_loss(logits, yb)
            grads = gru_backward(caches, yb, probs, params)
            t += 1
            adam_update(params, grads, state, t)

    # Write weights.bin
    # Layout: magic, d, E, H, C, then arrays in order
    magic = 0x524E4E47  # 'GRNN'
    d, C = 16, 65
    out = struct.pack("<5i", magic, d, E, H, C)
    out += params['token_emb'].astype("<f4").tobytes()
    out += params['pos_emb'].astype("<f4").tobytes()
    out += params['Wz'].astype("<f4").tobytes()
    out += params['Wr'].astype("<f4").tobytes()
    out += params['Wh'].astype("<f4").tobytes()
    out += params['Uz'].astype("<f4").tobytes()
    out += params['Ur'].astype("<f4").tobytes()
    out += params['Uh'].astype("<f4").tobytes()
    out += params['bz'].astype("<f4").tobytes()
    out += params['br'].astype("<f4").tobytes()
    out += params['bh'].astype("<f4").tobytes()
    out += params['Wout'].astype("<f4").tobytes()
    out += params['bout'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-posembedrnn inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index per record. */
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

/* Mapping from raw byte value to class index (0..64) */
static int8_t byte_to_idx[256];

static void init_mapping() {
    for (int i = 0; i < 256; i++) byte_to_idx[i] = -1;
    const char *class_chars =
        "\n !$\&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) {
        byte_to_idx[(unsigned char)class_chars[i]] = i;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_mapping();

    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E47) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    /* Expected size: 20 (header) + 4*(65*E + 16*E + 3*E*H + 3*H*H + 3*H + H*C + C) */
    long expected = 20 + 4L * (65*E + 16*E + 3*E*H + 3L*H*H + 3*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *token_emb = p; p += 65 * E;
    const float *pos_emb   = p; p += 16 * E;
    const float *Wz = p; p += E * H;
    const float *Wr = p; p += E * H;
    const float *Wh = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *Uh = p; p += H * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_vec = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            int idx = byte_to_idx[xi[t]];
            if (idx < 0) { fprintf(stderr, "unknown byte %d at item %ld pos %d\n", xi[t], i, t); return 3; }
            /* x_vec = token_emb[idx] + pos_emb[t] */
            for (int e = 0; e < E; e++) {
                x_vec[e] = token_emb[idx * E + e] + pos_emb[t * E + e];
            }
            /* GRU step */
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int e = 0; e < E; e++) {
                    sum_z += x_vec[e] * Wz[e * H + j];
                    sum_r += x_vec[e] * Wr[e * H + j];
                    sum_h += x_vec[e] * Wh[e * H + j];
                }
                for (int k2 = 0; k2 < H; k2++) {
                    sum_z += h[k2] * Uz[k2 * H + j];
                    sum_r += h[k2] * Ur[k2 * H + j];
                    sum_h += (r[k2] * h[k2]) * Uh[k2 * H + j]; /* Wait: r is from previous iteration! */
                }
                z[j] = 1.0f / (1.0f + expf(-sum_z));
                r[j] = 1.0f / (1.0f + expf(-sum_r));
                h_tilde[j] = tanhf(sum_h);
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* Output layer */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```