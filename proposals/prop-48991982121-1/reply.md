```hypothesis
We propose "label-gru": a gated recurrent unit with shared byte embeddings. The 16-byte context is processed sequentially, allowing the model to capture order-sensitive patterns that n-gram and bag-of-words models miss. Shared embeddings generalize across positions, and the GRU's gating handles variable relevance of past bytes. On character-level language modeling, small RNNs often surpass interpolated Kneser-Ney. If dev accuracy ≤ 0.5157 (the label-kn score), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid (tuned on the last 20% of train.in)
CONFIGS = [
    {"embed_dim": 32, "hidden_size": 64, "lr": 0.001, "epochs": 15, "batch": 64},
    {"embed_dim": 48, "hidden_size": 96, "lr": 0.001, "epochs": 15, "batch": 64},
    {"embed_dim": 64, "hidden_size": 128, "lr": 0.0005, "epochs": 20, "batch": 64},
]

SEED = 1
VOCAB = 256
CONTEXT = 16

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def init_weights(cfg, C):
    E, H = cfg["embed_dim"], cfg["hidden_size"]
    rng = np.random.default_rng(SEED)
    scale = lambda n: math.sqrt(6.0 / n)
    return {
        "embed": (rng.uniform(-1, 1, (VOCAB, E)) * scale(E)).astype(np.float32),
        "W_xz": (rng.uniform(-1, 1, (E, H)) * scale(E)).astype(np.float32),
        "W_xr": (rng.uniform(-1, 1, (E, H)) * scale(E)).astype(np.float32),
        "W_xh": (rng.uniform(-1, 1, (E, H)) * scale(E)).astype(np.float32),
        "W_hz": (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32),
        "W_hr": (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32),
        "W_hh": (rng.uniform(-1, 1, (H, H)) * scale(H)).astype(np.float32),
        "b_z": np.zeros(H, np.float32), "b_r": np.zeros(H, np.float32), "b_h": np.zeros(H, np.float32),
        "W_out": (rng.uniform(-1, 1, (H, C)) * scale(H)).astype(np.float32),
        "b_out": np.zeros(C, np.float32),
    }

def forward(weights, X_batch):
    B = X_batch.shape[0]
    E, H = weights["embed"].shape[1], weights["b_z"].shape[0]
    h = np.zeros((B, H), np.float32)
    # store for backward
    hs, zs, rs, h_tildes, es = [], [], [], [], []
    for t in range(CONTEXT):
        x_t = X_batch[:, t]
        e = weights["embed"][x_t]                 # (B, E)
        pre_z = e @ weights["W_xz"] + h @ weights["W_hz"] + weights["b_z"]
        z = sigmoid(pre_z)
        pre_r = e @ weights["W_xr"] + h @ weights["W_hr"] + weights["b_r"]
        r = sigmoid(pre_r)
        pre_h = e @ weights["W_xh"] + (r * h) @ weights["W_hh"] + weights["b_h"]
        h_tilde = np.tanh(pre_h)
        h = (1 - z) * h + z * h_tilde
        hs.append(h.copy()); zs.append(z); rs.append(r); h_tildes.append(h_tilde); es.append(e)
    logits = h @ weights["W_out"] + weights["b_out"]
    return logits, (hs, zs, rs, h_tildes, es)

def loss_and_grad(weights, X_batch, y_batch):
    B = X_batch.shape[0]
    C = weights["b_out"].shape[0]
    E, H = weights["embed"].shape[1], weights["b_z"].shape[0]
    logits, (hs, zs, rs, h_tildes, es) = forward(weights, X_batch)
    probs = softmax(logits)
    loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(B), y_batch] -= 1.0
    dlogits /= B
    # output layer gradients
    dW_out = hs[-1].T @ dlogits
    db_out = dlogits.sum(axis=0)
    dh_next = dlogits @ weights["W_out"].T
    # initialize gradients
    grads = {k: np.zeros_like(v) for k, v in weights.items()}
    grads["W_out"] = dW_out; grads["b_out"] = db_out
    # backprop through time
    for t in reversed(range(CONTEXT)):
        h_t = hs[t] if t > 0 else np.zeros((B, H), np.float32)
        z_t, r_t, h_tilde_t, e_t = zs[t], rs[t], h_tildes[t], es[t]
        dz = dh_next * (h_tilde_t - h_t)
        dh_tilde = dh_next * z_t
        dpre_h = dh_tilde * (1 - h_tilde_t**2)
        du = dpre_h @ weights["W_hh"].T
        dr = du * h_t
        dh_from_u = du * r_t
        dpre_r = dr * r_t * (1 - r_t)
        dpre_z = dz * z_t * (1 - z_t)
        dh = dh_from_u + dpre_r @ weights["W_hr"].T + dpre_z @ weights["W_hz"].T + dh_next * (1 - z_t)
        de = dpre_z @ weights["W_xz"].T + dpre_r @ weights["W_xr"].T + dpre_h @ weights["W_xh"].T
        # accumulate weight gradients
        grads["W_xz"] += e_t.T @ dpre_z
        grads["W_hz"] += h_t.T @ dpre_z
        grads["b_z"] += dpre_z.sum(axis=0)
        grads["W_xr"] += e_t.T @ dpre_r
        grads["W_hr"] += h_t.T @ dpre_r
        grads["b_r"] += dpre_r.sum(axis=0)
        grads["W_xh"] += e_t.T @ dpre_h
        grads["W_hh"] += (r_t * h_t).T @ dpre_h
        grads["b_h"] += dpre_h.sum(axis=0)
        # embedding gradients (scatter add)
        np.add.at(grads["embed"], X_batch[:, t], de)
        dh_next = dh
    return loss, grads

def train_gru(X, y, X_val, y_val, cfg, C, final=False):
    w = init_weights(cfg, C)
    # Adam state
    m = {k: np.zeros_like(v) for k, v in w.items()}
    v = {k: np.zeros_like(v) for k, v in w.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    N = X.shape[0]
    rng = np.random.default_rng(SEED)
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(N)
        for s in range(0, N, cfg["batch"]):
            idx = order[s:s+cfg["batch"]]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(w, Xb, yb)
            t += 1
            for k in w:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] * grads[k]
                m_hat = m[k] / (1 - beta1**t)
                v_hat = v[k] / (1 - beta2**t)
                w[k] -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + eps)
        if not final and X_val is not None:
            # validation accuracy
            logits, _ = forward(w, X_val)
            preds = logits.argmax(axis=1)
            acc = (preds == y_val).mean()
    return w

def evaluate(weights, X, y):
    logits, _ = forward(weights, X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def save_weights(weights, cfg, path):
    E, H = cfg["embed_dim"], cfg["hidden_size"]
    C = weights["b_out"].shape[0]
    magic = 0x47525531  # GRU1
    hdr = struct.pack("<5i", magic, VOCAB, E, H, C, CONTEXT)
    # order: embed, W_xz, W_xr, W_xh, W_hz, W_hr, W_hh, b_z, b_r, b_h, W_out, b_out
    body = b""
    for key in ["embed", "W_xz", "W_xr", "W_xh", "W_hz", "W_hr", "W_hh",
                "b_z", "b_r", "b_h", "W_out", "b_out"]:
        body += weights[key].astype("<f4").tobytes()
    open(path, "wb").write(hdr + body)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.array([list(b) for b in X_bytes], dtype=np.int32)
    y = np.array([b[0] for b in y_bytes], dtype=np.int64)
    C = card["classes"]
    N = X.shape[0]
    split = int(N * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_cfg = None
    best_w = None
    for cfg in CONFIGS:
        w = train_gru(X_train, y_train, X_tune, y_tune, cfg, C)
        acc = evaluate(w, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_w = w
    # final training on all data
    final_w = train_gru(X, y, None, None, best_cfg, C, final=True)
    save_weights(final_w, best_cfg, sys.argv[4])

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int vocab = hd[1], E = hd[2], H = hd[3], C = hd[4], L = hd[5];
    if (vocab != 256 || L != 16 || C != 65) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 24
        + (size_t)vocab * E
        + 3 * (size_t)E * H
        + 3 * (size_t)H * H
        + 3 * H
        + (size_t)H * C
        + C;
    expected *= sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    float *p = (float *)(wb + 24);
    float *embed = p; p += vocab * E;
    float *W_xz = p; p += E * H;
    float *W_xr = p; p += E * H;
    float *W_xh = p; p += E * H;
    float *W_hz = p; p += H * H;
    float *W_hr = p; p += H * H;
    float *W_hh = p; p += H * H;
    float *b_z = p; p += H;
    float *b_r = p; p += H;
    float *b_h = p; p += H;
    float *W_out = p; p += H * C;
    float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *e = malloc(E * sizeof(float));
    float *pre_z = malloc(H * sizeof(float));
    float *pre_r = malloc(H * sizeof(float));
    float *pre_h = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *u = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < L; t++) {
            unsigned char byte = xi[t];
            // e = embed[byte]
            memcpy(e, embed + (size_t)byte * E, E * sizeof(float));
            // pre_z = e @ W_xz + h @ W_hz + b_z
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hz[k2 * H + j];
                pre_z[j] = sum;
                z[j] = 1.0f / (1.0f + expf(-sum));
            }
            // pre_r = e @ W_xr + h @ W_hr + b_r
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hr[k2 * H + j];
                pre_r[j] = sum;
                r[j] = 1.0f / (1.0f + expf(-sum));
            }
            // u = r * h
            for (int j = 0; j < H; j++) u[j] = r[j] * h[j];
            // pre_h = e @ W_xh + u @ W_hh + b_h
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += u[k2] * W_hh[k2 * H + j];
                pre_h[j] = sum;
                h_tilde[j] = tanhf(sum);
            }
            // h_new = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_out + b_out
        for (int j = 0; j < C; j++) {
            float sum = b_out[j];
            for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_out[k2 * C + j];
            logits[j] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```