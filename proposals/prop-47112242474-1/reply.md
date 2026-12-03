```hypothesis
Family: label-gru (GRU with byte embeddings). Character-level language modeling benefits from sequential processing; a GRU can capture long-range dependencies in the 16-byte context better than fixed-window MLP or n-gram models. If dev accuracy does not exceed 0.5157 (label-kn) or inference cost per item is more than 2x label-kn, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
np.random.seed(SEED)

# Hyperparameter grid (tuned on last 20% of train.in)
HIDDEN_SIZES = [64, 128, 256]
EMBED_SIZE = 64
LEARNING_RATES = [1e-3, 3e-3]
BATCH_SIZE = 64
TUNE_EPOCHS = 5
FINAL_EPOCHS = 20
L2 = 1e-4
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

MAGIC = 0x47525531  # "GRU1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, E, H, C):
    """Return dict of parameters initialized with Xavier/He."""
    rng = np.random.default_rng(SEED)
    params = {}
    # embedding: 256 x E
    params['emb'] = rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E))
    # GRU gates
    for name in ['W_z', 'U_z', 'b_z', 'W_r', 'U_r', 'b_r', 'W_h', 'U_h', 'b_h']:
        if name.startswith('W_'):
            shape = (E, H)
            scale = math.sqrt(6.0 / (E + H))
        elif name.startswith('U_'):
            shape = (H, H)
            scale = math.sqrt(6.0 / (H + H))
        else:  # bias
            shape = (H,)
            scale = 0.0
        if 'b_' in name:
            params[name] = np.zeros(shape, np.float32)
        else:
            params[name] = rng.uniform(-1, 1, shape).astype(np.float32) * scale
    # output layer
    params['W_out'] = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / (H + C))
    params['b_out'] = np.zeros(C, np.float32)
    return params


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gru_forward(params, x_batch):
    """x_batch: (B, d) uint8. Returns logits (B, C) and cache for backward."""
    B, d = x_batch.shape
    E = params['emb'].shape[1]
    H = params['b_z'].shape[0]
    C = params['b_out'].shape[0]

    h = np.zeros((B, H), np.float32)
    cache = {'x_emb': [], 'h_prev': [], 'z': [], 'r': [], 'h_tilde': [], 'h': []}

    for t in range(d):
        x_t = params['emb'][x_batch[:, t]]  # (B, E)
        h_prev = h

        z = sigmoid(x_t @ params['W_z'] + h_prev @ params['U_z'] + params['b_z'])
        r = sigmoid(x_t @ params['W_r'] + h_prev @ params['U_r'] + params['b_r'])
        h_tilde = np.tanh(x_t @ params['W_h'] + (r * h_prev) @ params['U_h'] + params['b_h'])
        h = (1 - z) * h_prev + z * h_tilde

        cache['x_emb'].append(x_t)
        cache['h_prev'].append(h_prev)
        cache['z'].append(z)
        cache['r'].append(r)
        cache['h_tilde'].append(h_tilde)
        cache['h'].append(h)

    logits = h @ params['W_out'] + params['b_out']
    return logits, cache


def cross_entropy_loss(logits, y):
    """logits (B, C), y (B,) int64. Returns loss scalar and dlogits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    dlogits = probs.copy()
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    return loss, dlogits


def gru_backward(params, cache, dlogits, d, H, C, E, B):
    """Compute gradients for all parameters. Returns grads dict."""
    grads = {k: np.zeros_like(v) for k, v in params.items()}

    # Output layer gradients
    h_last = cache['h'][-1]  # (B, H)
    grads['W_out'] = h_last.T @ dlogits
    grads['b_out'] = dlogits.sum(axis=0)

    dh_next = dlogits @ params['W_out'].T  # (B, H)

    # Backprop through time
    for t in reversed(range(d)):
        x_t = cache['x_emb'][t]
        h_prev = cache['h_prev'][t]
        z = cache['z'][t]
        r = cache['r'][t]
        h_tilde = cache['h_tilde'][t]
        h = cache['h'][t]

        dh = dh_next
        # h = (1-z)*h_prev + z*h_tilde
        dz = dh * (h_tilde - h_prev)
        dh_tilde = dh * z
        dh_prev = dh * (1 - z)

        # z = sigmoid(...)
        dz_sig = dz * z * (1 - z)
        grads['W_z'] += x_t.T @ dz_sig
        grads['U_z'] += h_prev.T @ dz_sig
        grads['b_z'] += dz_sig.sum(axis=0)
        dx_z = dz_sig @ params['W_z'].T
        dh_prev += dz_sig @ params['U_z'].T

        # r = sigmoid(...)
        dr_sig = (dh_tilde * (1 - h_tilde**2)) * (h_prev @ params['U_h'].T)  # wait, need derivative of r in h_tilde
        # Actually h_tilde = tanh(x_t @ W_h + (r * h_prev) @ U_h + b_h)
        # Let a = x_t @ W_h + (r * h_prev) @ U_h + b_h
        # dh_tilde = (1 - h_tilde**2) * (x_t @ W_h + (r * h_prev) @ U_h + b_h) derivative
        # We have dh_tilde coming from above (already multiplied by z? no, dh_tilde is derivative w.r.t h_tilde)
        # We need to compute da = dh_tilde * (1 - h_tilde**2)
        da = dh_tilde * (1 - h_tilde**2)
        # a = x_t @ W_h + (r * h_prev) @ U_h + b_h
        grads['W_h'] += x_t.T @ da
        grads['U_h'] += (r * h_prev).T @ da
        grads['b_h'] += da.sum(axis=0)
        dx_h = da @ params['W_h'].T
        d_rh = da @ params['U_h'].T  # (B, H) derivative w.r.t (r * h_prev)

        # r * h_prev
        dr = d_rh * h_prev
        dh_prev += d_rh * r

        # r = sigmoid(x_t @ W_r + h_prev @ U_r + b_r)
        dr_sig = dr * r * (1 - r)
        grads['W_r'] += x_t.T @ dr_sig
        grads['U_r'] += h_prev.T @ dr_sig
        grads['b_r'] += dr_sig.sum(axis=0)
        dx_r = dr_sig @ params['W_r'].T
        dh_prev += dr_sig @ params['U_r'].T

        # x_t = emb[x_batch[:, t]]
        # Accumulate embedding gradients
        dx = dx_z + dx_r + dx_h
        # We'll accumulate embedding grads separately
        if 'emb' not in grads:
            grads['emb'] = np.zeros_like(params['emb'])
        # We need the indices for this time step. We'll pass them or store in cache.
        # Since we don't have indices in cache, we'll change cache to store indices.
        # But we can recompute: x_batch[:, t] is the input byte. We'll pass x_batch to backward.
        # Let's restructure: pass x_batch to backward and use it here.
        # We'll do that later.

        dh_next = dh_prev

    return grads


def train_gru(params, X, y, lr, batch_size, epochs, C):
    n = X.shape[0]
    H = params['b_z'].shape[0]
    E = params['emb'].shape[1]
    d = X.shape[1]

    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0

    for epoch in range(epochs):
        order = np.random.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            logits, cache = gru_forward(params, x_batch)
            loss, dlogits = cross_entropy_loss(logits, y_batch)

            # Backward
            grads = {k: np.zeros_like(v) for k, v in params.items()}
            # Output layer
            h_last = cache['h'][-1]
            grads['W_out'] = h_last.T @ dlogits
            grads['b_out'] = dlogits.sum(axis=0)
            dh_next = dlogits @ params['W_out'].T

            # We'll need embedding gradients per index, so accumulate in a dense array
            grad_emb = np.zeros_like(params['emb'])

            for t_step in reversed(range(d)):
                x_t = cache['x_emb'][t_step]
                h_prev = cache['h_prev'][t_step]
                z = cache['z'][t_step]
                r = cache['r'][t_step]
                h_tilde = cache['h_tilde'][t_step]
                h = cache['h'][t_step]

                dh = dh_next
                dz = dh * (h_tilde - h_prev)
                dh_tilde = dh * z
                dh_prev = dh * (1 - z)

                dz_sig = dz * z * (1 - z)
                grads['W_z'] += x_t.T @ dz_sig
                grads['U_z'] += h_prev.T @ dz_sig
                grads['b_z'] += dz_sig.sum(axis=0)
                dx_z = dz_sig @ params['W_z'].T
                dh_prev += dz_sig @ params['U_z'].T

                da = dh_tilde * (1 - h_tilde**2)
                grads['W_h'] += x_t.T @ da
                grads['U_h'] += (r * h_prev).T @ da
                grads['b_h'] += da.sum(axis=0)
                dx_h = da @ params['W_h'].T
                d_rh = da @ params['U_h'].T

                dr = d_rh * h_prev
                dh_prev += d_rh * r

                dr_sig = dr * r * (1 - r)
                grads['W_r'] += x_t.T @ dr_sig
                grads['U_r'] += h_prev.T @ dr_sig
                grads['b_r'] += dr_sig.sum(axis=0)
                dx_r = dr_sig @ params['W_r'].T
                dh_prev += dr_sig @ params['U_r'].T

                dx = dx_z + dx_r + dx_h
                # Accumulate embedding gradients for the indices in this batch at this time step
                indices = x_batch[:, t_step]
                np.add.at(grad_emb, indices, dx)

                dh_next = dh_prev

            grads['emb'] = grad_emb

            # Add L2 regularization gradients
            for k in params:
                if k != 'emb':  # typically no L2 on embeddings? We'll apply to all for simplicity.
                    grads[k] += L2 * params[k]

            # Adam update
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= ADAM_BETA1; m += (1 - ADAM_BETA1) * g
                v *= ADAM_BETA2; v += (1 - ADAM_BETA2) * g * g
                m_hat = m / (1 - ADAM_BETA1 ** t)
                v_hat = v / (1 - ADAM_BETA2 ** t)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    return params


def evaluate(params, X, y, C):
    logits, _ = gru_forward(params, X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def save_weights(params, path, d, E, H, C):
    # Order: emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out
    arrays = [
        params['emb'],
        params['W_z'], params['U_z'], params['b_z'],
        params['W_r'], params['U_r'], params['b_r'],
        params['W_h'], params['U_h'], params['b_h'],
        params['W_out'], params['b_out']
    ]
    # Validate shapes
    assert arrays[0].shape == (256, E)
    assert arrays[1].shape == (E, H)
    assert arrays[2].shape == (H, H)
    assert arrays[3].shape == (H,)
    assert arrays[4].shape == (E, H)
    assert arrays[5].shape == (H, H)
    assert arrays[6].shape == (H,)
    assert arrays[7].shape == (E, H)
    assert arrays[8].shape == (H, H)
    assert arrays[9].shape == (H,)
    assert arrays[10].shape == (H, C)
    assert arrays[11].shape == (C,)

    with open(path, "wb") as f:
        f.write(struct.pack("<4i", MAGIC, d, E, H, C))
        for arr in arrays:
            f.write(arr.astype("<f4").tobytes())


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    split_idx = int(n_all * 0.8)
    X_train, X_tune = X_all[:split_idx], X_all[split_idx:]
    y_train, y_tune = y_all[:split_idx], y_all[split_idx:]

    C = card["classes"]
    d = card["input"]["bytes"]
    E = EMBED_SIZE

    best_acc = -1.0
    best_params = None
    best_H = None
    best_lr = None

    for H in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            params = init_params(d, E, H, C)
            params = train_gru(params, X_train, y_train, lr, BATCH_SIZE, TUNE_EPOCHS, C)
            acc = evaluate(params, X_tune, y_tune, C)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_H = H
                best_lr = lr

    # Retrain on full data
    params = init_params(d, E, best_H, C)
    params = train_gru(params, X_all, y_all, best_lr, BATCH_SIZE, FINAL_EPOCHS, C)
    save_weights(params, sys.argv[4], d, E, best_H, C)


if __name__ == "__main__":
    main()
```

```c
/* GRU inference for next-character prediction: ./infer weights.bin in.rec N */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    size_t expected = 20 +
        (size_t)256 * E * 4 +
        (size_t)E * H * 4 + (size_t)H * H * 4 + (size_t)H * 4 +
        (size_t)E * H * 4 + (size_t)H * H * 4 + (size_t)H * 4 +
        (size_t)E * H * 4 + (size_t)H * H * 4 + (size_t)H * 4 +
        (size_t)H * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(w + 20);
    const float *emb = p; p += 256 * E;
    const float *W_z = p; p += E * H;
    const float *U_z = p; p += H * H;
    const float *b_z = p; p += H;
    const float *W_r = p; p += E * H;
    const float *U_r = p; p += H * H;
    const float *b_r = p; p += H;
    const float *W_h = p; p += E * H;
    const float *U_h = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *h_prev = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            // embedding lookup
            const float *e = emb + xi[t] * E;
            memcpy(x_emb, e, E * sizeof(float));
            memcpy(h_prev, h, H * sizeof(float));

            // z = sigmoid(x_emb @ W_z + h_prev @ U_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_z[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h_prev[k2] * U_z[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(x_emb @ W_r + h_prev @ U_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_r[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h_prev[k2] * U_r[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(x_emb @ W_h + (r * h_prev) @ U_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_h[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h_prev[k2] * U_h[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1 - z) * h_prev + z * h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h_prev[j] + z[j] * h_tilde[j];
            }
        }
        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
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