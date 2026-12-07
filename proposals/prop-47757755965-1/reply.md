```hypothesis
A small GRU with byte embeddings captures sequential dependencies better than n-grams.
Character-level language modeling benefits from recurrent state that compresses 16-byte history.
If dev accuracy does not exceed 0.5157 (label‑kn), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid (embed_dim, hidden_size, lr, val_epochs, final_epochs)
GRID = [
    (32, 64, 0.01, 10, 50),
    (64, 128, 0.001, 10, 50),
]
SEED = 1
BATCH = 64
L2 = 1e-4
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    mapping = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def encode_data(X_bytes, y_bytes, mapping):
    n, d = X_bytes.shape
    X = mapping[X_bytes]
    y = mapping[y_bytes[:, 0]]
    return X, y

def init_params(vocab, E, H, rng):
    scale = math.sqrt(6.0 / (vocab + E))
    embed = (rng.uniform(-scale, scale, (vocab, E))).astype(np.float32)
    def init_matrix(fan_in, fan_out):
        s = math.sqrt(6.0 / (fan_in + fan_out))
        return (rng.uniform(-s, s, (fan_in, fan_out))).astype(np.float32)
    def init_vec(size):
        return np.zeros(size, np.float32)
    W_z = init_matrix(E, H); U_z = init_matrix(H, H); b_z = init_vec(H)
    W_r = init_matrix(E, H); U_r = init_matrix(H, H); b_r = init_vec(H)
    W_h = init_matrix(E, H); U_h = init_matrix(H, H); b_h = init_vec(H)
    W_out = init_matrix(H, vocab); b_out = init_vec(vocab)
    return [embed, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def gru_forward(X, params, H):
    embed, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out = params
    n, seq_len = X.shape
    h = np.zeros((n, H), np.float32)
    caches = []
    for t in range(seq_len):
        x = embed[X[:, t]]          # (n, E)
        z = sigmoid(x @ W_z + h @ U_z + b_z)
        r = sigmoid(x @ W_r + h @ U_r + b_r)
        h_tilde = np.tanh(x @ W_h + (r * h) @ U_h + b_h)
        h_new = (1 - z) * h + z * h_tilde
        caches.append((x, h, z, r, h_tilde, h_new))
        h = h_new
    logits = h @ W_out + b_out
    return logits, caches

def cross_entropy_loss(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def gru_backward(caches, grad_logits, params, H, seq_len):
    embed, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out = params
    n = grad_logits.shape[0]
    dW_out = caches[-1][4].T @ grad_logits  # h_last.T @ grad_logits
    db_out = grad_logits.sum(axis=0)
    dh_next = grad_logits @ W_out.T
    grads = [np.zeros_like(p) for p in params]
    grads[-2] = dW_out; grads[-1] = db_out
    for t in reversed(range(seq_len)):
        x, h_prev, z, r, h_tilde, h_new = caches[t]
        dh = dh_next
        dz = dh * (h_tilde - h_prev)
        dr = dh * z * (1 - h_tilde**2) * (h_prev @ U_h.T)
        dh_tilde = dh * z
        # gradients for h_tilde
        dW_h = x.T @ dh_tilde
        dU_h = (r * h_prev).T @ dh_tilde
        db_h = dh_tilde.sum(axis=0)
        dx_h = dh_tilde @ W_h.T
        d(rh) = dh_tilde @ U_h.T
        dr = dr + d(rh) * h_prev
        dh_prev_r = d(rh) * r
        # gradients for r
        dr_sig = dr * r * (1 - r)
        dW_r = x.T @ dr_sig
        dU_r = h_prev.T @ dr_sig
        db_r = dr_sig.sum(axis=0)
        dx_r = dr_sig @ W_r.T
        dh_prev_r += dr_sig @ U_r.T
        # gradients for z
        dz_sig = dz * z * (1 - z)
        dW_z = x.T @ dz_sig
        dU_z = h_prev.T @ dz_sig
        db_z = dz_sig.sum(axis=0)
        dx_z = dz_sig @ W_z.T
        dh_prev_z = dz_sig @ U_z.T
        # total dx and dh_prev
        dx = dx_h + dx_r + dx_z
        dh_prev = dh_prev_r + dh_prev_z + (1 - z) * dh
        # accumulate embedding gradients
        grads[0][X[:, t]] += dx
        # accumulate parameter gradients
        grads[1] += dW_z; grads[2] += dU_z; grads[3] += db_z
        grads[4] += dW_r; grads[5] += dU_r; grads[6] += db_r
        grads[7] += dW_h; grads[8] += dU_h; grads[9] += db_h
        dh_next = dh_prev
    return grads

def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        if p is None: continue
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # L2 weight decay
        if p.ndim == 2: p -= lr * L2 * p

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, vocab, E, H, lr, epochs, rng, X_val=None, y_val=None):
    params = init_params(vocab, E, H, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    best_val_acc = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, caches = gru_forward(xb, params, H)
            loss, grad_logits = cross_entropy_loss(logits, yb)
            grads = gru_backward(caches, grad_logits, params, H, xb.shape[1])
            t += 1
            adam_step(params, grads, state, t, lr)
        if X_val is not None:
            val_logits, _ = gru_forward(X_val, params, H)
            val_acc = accuracy(val_logits, y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        params = best_params
    return params

def write_weights(params, vocab, E, H, context_len, mapping, path):
    embed, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out = params
    magic = 0x31555247  # 'GRU1' little-endian
    header = struct.pack("<5i", magic, E, H, vocab, context_len)
    arrays = [embed, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(path, "wb").write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    vocab = card["classes"]
    context_len = card["input"]["bytes"]
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, context_len)
    y_bytes = np.frombuffer(b"".join(records(sys.argv[3])), dtype=np.uint8).reshape(-1, 1)
    X, y = encode_data(X_bytes, y_bytes, mapping)
    n = X.shape[0]
    val_size = n // 5
    X_train, y_train = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]
    rng = np.random.default_rng(SEED)
    best_config = None
    best_val_acc = -1
    best_params = None
    for E, H, lr, val_epochs, final_epochs in GRID:
        cfg_rng = np.random.default_rng(SEED)
        params = train_model(X_train, y_train, vocab, E, H, lr, val_epochs, cfg_rng, X_val, y_val)
        val_logits, _ = gru_forward(X_val, params, H)
        val_acc = accuracy(val_logits, y_val)
        print(f"Config E={E} H={H} lr={lr} val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_config = (E, H, lr, final_epochs)
            best_params = params
    E, H, lr, final_epochs = best_config
    print(f"Best config: E={E} H={H} lr={lr} final_epochs={final_epochs}")
    final_rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, vocab, E, H, lr, final_epochs, final_rng)
    write_weights(final_params, vocab, E, H, context_len, mapping, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x31555247) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], vocab = hd[3], context_len = hd[4];
    if (vocab != 65 || context_len != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * ( (long)vocab * E + 3L * (E * H + H * H + H) + (long)H * vocab + vocab );
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(wb + 20);
    const float *embed = p; p += vocab * E;
    const float *W_z = p; p += E * H;
    const float *U_z = p; p += H * H;
    const float *b_z = p; p += H;
    const float *W_r = p; p += E * H;
    const float *U_r = p; p += H * H;
    const float *b_r = p; p += H;
    const float *W_h = p; p += E * H;
    const float *U_h = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * vocab;
    const float *b_out = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    static const uint8_t byte_to_class[256] = {
        255,255,255,255,255,255,255,255,255,255,0,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        1,255,2,255,3,4,5,6,7,255,255,8,9,10,11,12,
        13,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,
        30,31,32,33,34,35,36,37,38,39,255,255,255,255,255,255,
        255,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,
        56,57,58,59,60,61,62,63,64,255,255,255,255,255,255,255
    };
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_embed = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(vocab * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, context_len); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < context_len; t++) {
            int cls = byte_to_class[xi[t]];
            if (cls == 255) cls = 0;
            const float *e = embed + cls * E;
            for (int u = 0; u < H; u++) {
                float sum_z = b_z[u], sum_r = b_r[u], sum_h = b_h[u];
                for (int v = 0; v < E; v++) {
                    float ev = e[v];
                    sum_z += ev * W_z[v * H + u];
                    sum_r += ev * W_r[v * H + u];
                    sum_h += ev * W_h[v * H + u];
                }
                for (int v = 0; v < H; v++) {
                    float hv = h[v];
                    sum_z += hv * U_z[v * H + u];
                    sum_r += hv * U_r[v * H + u];
                }
                z[u] = sigmoid(sum_z);
                r[u] = sigmoid(sum_r);
            }
            for (int u = 0; u < H; u++) {
                float sum_h = b_h[u];
                for (int v = 0; v < E; v++) sum_h += e[v] * W_h[v * H + u];
                for (int v = 0; v < H; v++) sum_h += r[v] * h[v] * U_h[v * H + u];
                h_tilde[u] = tanh_f(sum_h);
            }
            for (int u = 0; u < H; u++) {
                h_new[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < vocab; c++) {
            float sum = b_out[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[u * vocab + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < vocab; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```