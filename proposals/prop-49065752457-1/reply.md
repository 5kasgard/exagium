```hypothesis
Family: label-gru (small GRU with shared embeddings). A gated recurrent unit processes the 16-byte context sequentially, capturing positional dependencies better than n-grams or fixed-window MLPs. Shared embeddings reduce parameters and improve generalization. With 32-64 hidden units, it should surpass interpolated Kneser-Ney (0.5157) on dev while keeping inference under ~200k instructions/item. Failure if dev accuracy ≤0.50.
```

```python
"""label-gru: GRU language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: shared byte embeddings -> GRU (hidden units) -> linear output.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x47525531, embed_dim, hidden, classes; float32 arrays in order:
E[256,embed], Wz[embed,hidden], Uz[hidden,hidden], bz[hidden],
Wr[embed,hidden], Ur[hidden,hidden], br[hidden],
Wh[embed,hidden], Uh[hidden,hidden], bh[hidden],
W_out[hidden,classes], b_out[classes]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 20
SAMPLES_PER_EPOCH = 600000  # not used directly, we use epochs
LR_GRID = [1e-3, 3e-3]
HIDDEN_GRID = [32, 64]
EMBED_GRID = [32, 64]
L2 = 1e-5
ADAM_BETA1, ADAM_BETA2, ADAM_EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_loss(logits, y):
    # logits: (batch, classes), y: (batch,) int
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    log_sum_exp = np.log(np.exp(logits).sum(axis=1))
    loss = -logits[np.arange(batch), y] + log_sum_exp
    return loss.mean()


def gru_forward_backward(X_batch, y_batch, params):
    """X_batch: (batch, 16) uint8, y_batch: (batch,) int.
    Returns loss, gradients dict with same keys as params."""
    batch, seq_len = X_batch.shape
    embed_dim = params['E'].shape[1]
    hidden = params['Wz'].shape[1]
    classes = params['W_out'].shape[1]

    # Storage for BPTT
    hs = np.zeros((batch, seq_len + 1, hidden), dtype=np.float32)
    zs = np.zeros((batch, seq_len, hidden), dtype=np.float32)
    rs = np.zeros((batch, seq_len, hidden), dtype=np.float32)
    h_tildes = np.zeros((batch, seq_len, hidden), dtype=np.float32)
    es = np.zeros((batch, seq_len, embed_dim), dtype=np.float32)

    h = np.zeros((batch, hidden), dtype=np.float32)
    hs[:, 0] = h

    # Forward
    for t in range(seq_len):
        x_t = X_batch[:, t]  # (batch,)
        e = params['E'][x_t]  # (batch, embed_dim)
        es[:, t] = e

        z = sigmoid(e @ params['Wz'] + h @ params['Uz'] + params['bz'])
        r = sigmoid(e @ params['Wr'] + h @ params['Ur'] + params['br'])
        h_tilde = np.tanh(e @ params['Wh'] + (r * h) @ params['Uh'] + params['bh'])
        h = (1 - z) * h + z * h_tilde

        zs[:, t] = z
        rs[:, t] = r
        h_tildes[:, t] = h_tilde
        hs[:, t + 1] = h

    logits = h @ params['W_out'] + params['b_out']
    loss = cross_entropy_loss(logits, y_batch)

    # Backward
    grads = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}

    # dL/dlogits
    probs = softmax(logits)
    probs[np.arange(batch), y_batch] -= 1.0
    dlogits = probs / batch  # (batch, classes)

    # Output layer gradients
    grads['W_out'] = hs[:, -1].T @ dlogits
    grads['b_out'] = dlogits.sum(axis=0)

    dh_next = dlogits @ params['W_out'].T  # (batch, hidden)

    # BPTT through GRU
    for t in reversed(range(seq_len)):
        h_prev = hs[:, t]
        h_cur = hs[:, t + 1]
        z = zs[:, t]
        r = rs[:, t]
        h_tilde = h_tildes[:, t]
        e = es[:, t]

        # dh = dh_next + (from next step? no, dh_next already includes gradient from next step)
        # Actually, dh_next is gradient wrt h_cur from future steps (including output).
        # We need to compute gradients wrt parameters at this step and dh_prev.

        # h_cur = (1 - z) * h_prev + z * h_tilde
        dh_prev = dh_next * (1 - z)
        dz = dh_next * (h_tilde - h_prev)
        dh_tilde = dh_next * z
        dr = dh_tilde * (1 - h_tilde**2) * (h_prev @ params['Uh'].T)  # (batch, hidden)

        # z = sigmoid(e Wz + h_prev Uz + bz)
        dz_pre = dz * z * (1 - z)
        grads['Wz'] += e.T @ dz_pre
        grads['Uz'] += h_prev.T @ dz_pre
        grads['bz'] += dz_pre.sum(axis=0)

        # r = sigmoid(e Wr + h_prev Ur + br)
        dr_pre = dr * r * (1 - r)
        grads['Wr'] += e.T @ dr_pre
        grads['Ur'] += h_prev.T @ dr_pre
        grads['br'] += dr_pre.sum(axis=0)

        # h_tilde = tanh(e Wh + (r * h_prev) Uh + bh)
        dh_tilde_pre = dh_tilde * (1 - h_tilde**2)
        grads['Wh'] += e.T @ dh_tilde_pre
        grads['Uh'] += (r * h_prev).T @ dh_tilde_pre
        grads['bh'] += dh_tilde_pre.sum(axis=0)

        # Gradient wrt e
        de = (dz_pre @ params['Wz'].T +
              dr_pre @ params['Wr'].T +
              dh_tilde_pre @ params['Wh'].T)
        # Accumulate embedding gradients (scatter add)
        x_t = X_batch[:, t]
        np.add.at(grads['E'], x_t, de)

        # Gradient wrt h_prev from z, r, h_tilde paths
        dh_prev += (dz_pre @ params['Uz'].T +
                    dr_pre @ params['Ur'].T +
                    (dh_tilde_pre * r[:, np.newaxis]) @ params['Uh'].T)

        dh_next = dh_prev  # for next iteration (previous time step)

    # Add L2 regularization gradients
    for k in params:
        if k != 'E':  # embeddings usually not regularized, but we can
            grads[k] += L2 * params[k]

    return loss, grads


def evaluate(X, y, params, batch_size=1024):
    correct = 0
    total = 0
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size]
        yb = y[i:i+batch_size]
        batch = xb.shape[0]
        hidden = params['Wz'].shape[1]
        h = np.zeros((batch, hidden), dtype=np.float32)
        for t in range(16):
            e = params['E'][xb[:, t]]
            z = sigmoid(e @ params['Wz'] + h @ params['Uz'] + params['bz'])
            r = sigmoid(e @ params['Wr'] + h @ params['Ur'] + params['br'])
            h_tilde = np.tanh(e @ params['Wh'] + (r * h) @ params['Uh'] + params['bh'])
            h = (1 - z) * h + z * h_tilde
        logits = h @ params['W_out'] + params['b_out']
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
        total += batch
    return correct / total


def init_params(embed_dim, hidden, classes, rng):
    params = {}
    # Embeddings: uniform [-0.1, 0.1]
    params['E'] = rng.uniform(-0.1, 0.1, (256, embed_dim)).astype(np.float32)
    # GRU weights: Xavier uniform
    def xavier(in_dim, out_dim):
        limit = math.sqrt(6.0 / (in_dim + out_dim))
        return rng.uniform(-limit, limit, (in_dim, out_dim)).astype(np.float32)
    params['Wz'] = xavier(embed_dim, hidden)
    params['Uz'] = xavier(hidden, hidden)
    params['bz'] = np.zeros(hidden, dtype=np.float32)
    params['Wr'] = xavier(embed_dim, hidden)
    params['Ur'] = xavier(hidden, hidden)
    params['br'] = np.zeros(hidden, dtype=np.float32)
    params['Wh'] = xavier(embed_dim, hidden)
    params['Uh'] = xavier(hidden, hidden)
    params['bh'] = np.zeros(hidden, dtype=np.float32)
    params['W_out'] = xavier(hidden, classes)
    params['b_out'] = np.zeros(classes, dtype=np.float32)
    return params


def adam_update(params, grads, state, lr, t):
    for k in params:
        m, v = state[k]
        g = grads[k]
        m *= ADAM_BETA1; m += (1 - ADAM_BETA1) * g
        v *= ADAM_BETA2; v += (1 - ADAM_BETA2) * g * g
        m_hat = m / (1 - ADAM_BETA1 ** t)
        v_hat = v / (1 - ADAM_BETA2 ** t)
        params[k] -= lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)


def train_model(X_train, y_train, X_val, y_val, embed_dim, hidden, lr, epochs, rng):
    classes = 65
    params = init_params(embed_dim, hidden, classes, rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    n = len(X_train)
    steps_per_epoch = max(1, n // BATCH)
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_train[idx]
            yb = y_train[idx]
            loss, grads = gru_forward_backward(xb, yb, params)
            t += 1
            adam_update(params, grads, state, lr, t)
        # Validation
        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Deep copy
            best_params = {k: v.copy() for k, v in params.items()}
    return best_params, best_val_acc


def save_weights(params, embed_dim, hidden, classes, path):
    # magic, embed_dim, hidden, classes
    header = struct.pack("<4i", 0x47525531, embed_dim, hidden, classes)
    # Order: E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, W_out, b_out
    arrays = [
        params['E'], params['Wz'], params['Uz'], params['bz'],
        params['Wr'], params['Ur'], params['br'],
        params['Wh'], params['Uh'], params['bh'],
        params['W_out'], params['b_out']
    ]
    # Ensure float32 little-endian
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    with open(path, "wb") as f:
        f.write(header)
        f.write(body)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    classes = card["classes"]
    assert d == 16 and classes == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Tuning split: last 20% of train.in in file order
    n = len(X)
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    best_config = None
    best_val_acc = -1.0
    best_params = None

    for embed_dim in EMBED_GRID:
        for hidden in HIDDEN_GRID:
            for lr in LR_GRID:
                # Use a fixed seed for each config to ensure reproducibility
                config_rng = np.random.default_rng(SEED + embed_dim * 1000 + hidden * 10 + int(lr * 10000))
                params, val_acc = train_model(X_train, y_train, X_val, y_val,
                                              embed_dim, hidden, lr, MAX_EPOCHS, config_rng)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_config = (embed_dim, hidden, lr)
                    best_params = params

    # Retrain on full data with best config
    embed_dim, hidden, lr = best_config
    final_rng = np.random.default_rng(SEED + 9999)
    final_params, _ = train_model(X, y, X_val, y_val, embed_dim, hidden, lr, MAX_EPOCHS, final_rng)

    save_weights(final_params, embed_dim, hidden, classes, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input records: 16 bytes each. Output: one byte class index per record. */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf_fast(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int embed_dim = hd[1], hidden = hd[2], classes = hd[3];
    if (classes != 65 || embed_dim <= 0 || hidden <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    /* Expected floats count */
    long expected_floats = 256L * embed_dim
        + 3L * (embed_dim * hidden + hidden * hidden + hidden)
        + hidden * classes + classes;
    long expected_bytes = 16 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    float *p = (float *)(wb + 16);
    float *E = p; p += 256 * embed_dim;
    float *Wz = p; p += embed_dim * hidden;
    float *Uz = p; p += hidden * hidden;
    float *bz = p; p += hidden;
    float *Wr = p; p += embed_dim * hidden;
    float *Ur = p; p += hidden * hidden;
    float *br = p; p += hidden;
    float *Wh = p; p += embed_dim * hidden;
    float *Uh = p; p += hidden * hidden;
    float *bh = p; p += hidden;
    float *W_out = p; p += hidden * classes;
    float *b_out = p; p += classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden, sizeof(float));
    float *h_new = malloc(hidden * sizeof(float));
    float *e = malloc(embed_dim * sizeof(float));
    float *z = malloc(hidden * sizeof(float));
    float *r = malloc(hidden * sizeof(float));
    float *h_tilde = malloc(hidden * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, hidden * sizeof(float));
        for (int t = 0; t < 16; t++) {
            unsigned char byte = xi[t];
            const float *e_row = E + byte * embed_dim;
            memcpy(e, e_row, embed_dim * sizeof(float));

            /* z = sigmoid(e Wz + h Uz + bz) */
            for (int j = 0; j < hidden; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < embed_dim; k2++) sum += e[k2] * Wz[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * Uz[k2 * hidden + j];
                z[j] = sigmoidf(sum);
            }
            /* r = sigmoid(e Wr + h Ur + br) */
            for (int j = 0; j < hidden; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < embed_dim; k2++) sum += e[k2] * Wr[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * Ur[k2 * hidden + j];
                r[j] = sigmoidf(sum);
            }
            /* h_tilde = tanh(e Wh + (r*h) Uh + bh) */
            for (int j = 0; j < hidden; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < embed_dim; k2++) sum += e[k2] * Wh[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += r[k2] * h[k2] * Uh[k2 * hidden + j];
                h_tilde[j] = tanhf_fast(sum);
            }
            /* h = (1-z)*h + z*h_tilde */
            for (int j = 0; j < hidden; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, hidden * sizeof(float));
        }
        /* logits = h W_out + b_out */
        for (int c = 0; c < classes; c++) {
            float sum = b_out[c];
            for (int j = 0; j < hidden; j++) sum += h[j] * W_out[j * classes + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```