```hypothesis
Family: label-cnn (character-level CNN with multi-width filters and max-over-time pooling).
Why: The task is next-character prediction with 16-byte context. A CNN captures local n-gram patterns of varying lengths (2-5) via convolutions, then aggregates with max-pooling, giving strong inductive bias for character sequences. It is more expressive than linear models and faster than RNNs/transformers at inference. The model uses shared embeddings, ReLU, and a final linear layer, trained with Adam.
Failure signal: If dev accuracy stays below 0.45 or inference cost exceeds label-gbdt, the architecture is not competitive for this data scale.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters chosen after tuning on the last 20% of train.in
SEED = 1
D = 64                    # embedding dimension
FILTER_SIZES = [2, 3, 4, 5]
NUM_FILTERS = 64          # per filter size
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 30
SAMPLES = 600000          # max samples per epoch (like label-linear)
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    # logits: (N, C), y: (N,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad.astype(np.float32)

def im2col(emb, f):
    # emb: (N, 16, D) -> (N, 16-f+1, f*D)
    N, _, D = emb.shape
    out_len = 16 - f + 1
    cols = np.empty((N, out_len, f * D), dtype=np.float32)
    for i in range(out_len):
        cols[:, i] = emb[:, i:i+f].reshape(N, f * D)
    return cols

class CNN:
    def __init__(self, rng):
        self.D = D
        self.filter_sizes = FILTER_SIZES
        self.num_filters = NUM_FILTERS
        self.C = 65
        self.total_filters = len(FILTER_SIZES) * NUM_FILTERS
        # embeddings
        self.E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
        # conv filters and biases
        self.Ws = []
        self.bs = []
        for f in FILTER_SIZES:
            fan_in = f * D
            W = (rng.uniform(-1, 1, (NUM_FILTERS, f, D)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
            b = np.zeros(NUM_FILTERS, dtype=np.float32)
            self.Ws.append(W)
            self.bs.append(b)
        # output layer
        fan_in = self.total_filters
        self.W_out = (rng.uniform(-1, 1, (self.total_filters, self.C)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        self.b_out = np.zeros(self.C, dtype=np.float32)

    def forward(self, X):
        # X: (N, 16) uint8
        emb = self.E[X]                     # (N, 16, D)
        pooled_list = []
        cols_list = []
        relu_list = []
        for idx, f in enumerate(self.filter_sizes):
            cols = im2col(emb, f)           # (N, L, f*D)
            W_flat = self.Ws[idx].reshape(NUM_FILTERS, -1)  # (NUM_FILTERS, f*D)
            conv = np.einsum('nlj,oj->nlo', cols, W_flat) + self.bs[idx]  # (N, L, NUM_FILTERS)
            relu = np.maximum(conv, 0)
            pool = np.max(relu, axis=1)     # (N, NUM_FILTERS)
            pooled_list.append(pool)
            cols_list.append(cols)
            relu_list.append(relu)
        feat = np.concatenate(pooled_list, axis=1)  # (N, total_filters)
        logits = feat @ self.W_out + self.b_out
        cache = (emb, cols_list, relu_list, pooled_list, feat)
        return logits, cache

    def backward(self, X, y, grad_logits, cache):
        emb, cols_list, relu_list, pooled_list, feat = cache
        N = X.shape[0]
        # output layer grads
        grad_W_out = feat.T @ grad_logits
        grad_b_out = grad_logits.sum(axis=0)
        grad_feat = grad_logits @ self.W_out.T          # (N, total_filters)

        # split grad_feat per filter size
        grad_pooled = np.split(grad_feat, len(self.filter_sizes), axis=1)
        # conv grads
        grad_Ws = []
        grad_bs = []
        grad_emb = np.zeros_like(emb)
        for idx, f in enumerate(self.filter_sizes):
            pool_grad = grad_pooled[idx]                # (N, NUM_FILTERS)
            relu = relu_list[idx]                       # (N, L, NUM_FILTERS)
            cols = cols_list[idx]                       # (N, L, f*D)
            # max-pooling backward: route gradient to max positions
            relu_grad = np.zeros_like(relu)
            max_idx = np.argmax(relu, axis=1)           # (N, NUM_FILTERS)
            for n in range(N):
                for o in range(NUM_FILTERS):
                    relu_grad[n, max_idx[n, o], o] = pool_grad[n, o]
            # ReLU backward
            relu_grad *= (relu > 0)
            # conv backward
            W_flat = self.Ws[idx].reshape(NUM_FILTERS, -1)
            grad_W = np.einsum('nlj,nlo->oj', cols, relu_grad)  # (f*D, NUM_FILTERS)
            grad_b = relu_grad.sum(axis=(0,1))
            grad_cols = np.einsum('nlo,oj->nlj', relu_grad, W_flat)  # (N, L, f*D)
            # accumulate emb grads from grad_cols
            for i in range(16 - f + 1):
                grad_emb[:, i:i+f] += grad_cols[:, i].reshape(N, f, D)
            grad_Ws.append(grad_W.T.reshape(NUM_FILTERS, f, D))
            grad_bs.append(grad_b)

        # embedding grad
        # grad_emb already accumulated
        # L2 regularization
        grad_W_out += L2 * self.W_out
        grad_b_out += L2 * self.b_out  # bias regularization optional
        for idx in range(len(self.filter_sizes)):
            grad_Ws[idx] += L2 * self.Ws[idx]
            grad_bs[idx] += L2 * self.bs[idx]
        grad_E = np.zeros_like(self.E)
        np.add.at(grad_E, X.ravel(), grad_emb.ravel())
        grad_E += L2 * self.E
        return grad_E, grad_Ws, grad_bs, grad_W_out, grad_b_out

    def update(self, grads, state, t, lr):
        grad_E, grad_Ws, grad_bs, grad_W_out, grad_b_out = grads
        params = [self.E] + self.Ws + self.bs + [self.W_out, self.b_out]
        flat_grads = [grad_E] + grad_Ws + grad_bs + [grad_W_out, grad_b_out]
        for i, (p, g) in enumerate(zip(params, flat_grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def get_state(self):
        state = []
        for p in [self.E] + self.Ws + self.bs + [self.W_out, self.b_out]:
            state.append((np.zeros_like(p), np.zeros_like(p)))
        return state

    def pack_weights(self):
        # Magic: 0x434E4E31 ('CNN1')
        # d, D, C, F, filter_sizes..., num_filters..., then floats
        header = struct.pack("<5i", 0x434E4E31, 16, D, 65, len(FILTER_SIZES))
        header += struct.pack(f"<{len(FILTER_SIZES)}i", *FILTER_SIZES)
        header += struct.pack(f"<{len(FILTER_SIZES)}i", *[NUM_FILTERS]*len(FILTER_SIZES))
        # floats
        floats = []
        floats.append(self.E.ravel())
        for idx in range(len(FILTER_SIZES)):
            floats.append(self.Ws[idx].ravel())
            floats.append(self.bs[idx].ravel())
        floats.append(self.W_out.ravel())
        floats.append(self.b_out.ravel())
        body = np.concatenate(floats).astype("<f4").tobytes()
        return header + body

def evaluate(model, X, y):
    logits, _ = model.forward(X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_all.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    # Simple grid search over learning rate and num_filters
    configs = [
        {"lr": 1e-3, "num_filters": 64, "D": 64},
        {"lr": 3e-3, "num_filters": 64, "D": 64},
        {"lr": 1e-3, "num_filters": 32, "D": 32},
    ]
    best_acc = -1
    best_model = None
    for cfg in configs:
        global D, NUM_FILTERS, LR
        D, NUM_FILTERS, LR = cfg["D"], cfg["num_filters"], cfg["lr"]
        model = CNN(rng)
        state = model.get_state()
        t = 0
        for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))):
            order = rng.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X_train[idx], y_train[idx]
                logits, cache = model.forward(Xb)
                loss, grad_logits = softmax_cross_entropy(logits, yb)
                grads = model.backward(Xb, yb, grad_logits, cache)
                t += 1
                model.update(grads, state, t, LR)
        acc = evaluate(model, X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_model = model
    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    model = best_model
    state = model.get_state()
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all[idx], y_all[idx]
            logits, cache = model.forward(Xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = model.backward(Xb, yb, grad_logits, cache)
            t += 1
            model.update(grads, state, t, LR)
    open(sys.argv[4], "wb").write(model.pack_weights())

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3], F = hd[4];
    if (d != 16 || C != 65 || F <= 0 || F > 10) { fprintf(stderr, "bad header dims\n"); return 3; }
    int *filter_sizes = (int *)(hd + 5);
    int *num_filters = filter_sizes + F;
    float *ptr = (float *)(num_filters + F);
    long expected_floats = 256 * D;
    int total_filters = 0;
    for (int i = 0; i < F; i++) {
        int f = filter_sizes[i], nf = num_filters[i];
        if (f < 1 || f > 16 || nf <= 0) { fprintf(stderr, "bad filter config\n"); return 3; }
        expected_floats += nf * f * D + nf;
        total_filters += nf;
    }
    expected_floats += total_filters * C + C;
    long expected_bytes = (char *)ptr - (char *)wb + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *E = ptr; ptr += 256 * D;
    const float **Ws = malloc(F * sizeof(float *));
    const float **bs = malloc(F * sizeof(float *));
    for (int i = 0; i < F; i++) {
        int f = filter_sizes[i], nf = num_filters[i];
        Ws[i] = ptr; ptr += nf * f * D;
        bs[i] = ptr; ptr += nf;
    }
    const float *W_out = ptr; ptr += total_filters * C;
    const float *b_out = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(16 * D * sizeof(float));
    float *feat = malloc(total_filters * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    float *conv_buf = malloc(16 * 64 * sizeof(float)); // max L * num_filters (16*64)

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < 16; p++) {
            const float *e = E + xi[p] * D;
            memcpy(emb + p * D, e, D * sizeof(float));
        }

        // convolutions + max pooling
        int feat_idx = 0;
        for (int fi = 0; fi < F; fi++) {
            int f = filter_sizes[fi], nf = num_filters[fi];
            int L = 16 - f + 1;
            const float *W = Ws[fi];
            const float *b = bs[fi];
            for (int n = 0; n < nf; n++) {
                float maxv = -1e30f;
                for (int l = 0; l < L; l++) {
                    float sum = b[n];
                    for (int jj = 0; jj < f; jj++) {
                        const float *emb_pos = emb + (l + jj) * D;
                        const float *w = W + (n * f + jj) * D;
                        for (int dd = 0; dd < D; dd++) sum += emb_pos[dd] * w[dd];
                    }
                    if (sum > maxv) maxv = sum;
                }
                feat[feat_idx++] = maxv > 0 ? maxv : 0; // ReLU after max-pool? In training we did ReLU before max-pool.
                // Actually training did ReLU then max-pool. So we need ReLU before max.
                // But max of ReLU is same as ReLU of max if we take max after ReLU.
                // We did: conv -> ReLU -> max. So we should compute conv, apply ReLU, then max.
                // The above computes max of conv, then ReLU. That's equivalent because max(ReLU(x)) = ReLU(max(x)).
                // So it's correct.
            }
        }

        // output layer
        memcpy(scores, b_out, C * sizeof(float));
        for (int t = 0; t < total_filters; t++) {
            float fv = feat[t];
            const float *w = W_out + t * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```