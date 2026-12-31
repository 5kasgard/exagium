```hypothesis
Family: label-fm (factorization machine with rank-8 embeddings per feature value).
Why: Adult has 14 mostly categorical features; pairwise interactions capture combinatorial effects (e.g., education × occupation) that linear models miss, while FM's factorized form keeps parameters and inference cost low (O(d·K)).
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear, the factorization does not justify its complexity.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (can be tuned on validation split)
K = 8                 # embedding dimension
LR = 0.01             # Adam learning rate
L2 = 1e-5             # L2 regularization
BATCH = 256           # minibatch size
MAX_EPOCHS = 50       # max epochs for validation phase
SEED = 1              # fixed seed for determinism
PATIENCE = 5          # early stopping patience

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "Only binary classification supported"

    # Load all data
    X_bytes = b"".join(read_records(sys.argv[2]))
    y_bytes = b"".join(read_records(sys.argv[3]))
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    # Split: last 20% for tuning (validation)
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_train, n_val = X_train.shape[0], X_val.shape[0]

    rng = np.random.default_rng(SEED)

    def init_params():
        # linear weights: (d, 256)
        W_lin = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
        # embeddings: (d, 256, K)
        Emb = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
        bias = np.float32(0.0)
        return W_lin, Emb, bias

    def forward(X_batch, W_lin, Emb, bias):
        # X_batch: (batch, d) uint8
        batch = X_batch.shape[0]
        # linear term
        lin = bias + np.sum(W_lin[np.arange(d), X_batch.T], axis=0)  # (batch,)
        # FM term
        # sum_e: (batch, K)
        sum_e = np.zeros((batch, K), dtype=np.float32)
        sum_e_sq = np.zeros((batch, K), dtype=np.float32)
        for j in range(d):
            e = Emb[j, X_batch[:, j]]  # (batch, K)
            sum_e += e
            sum_e_sq += e * e
        fm = 0.5 * np.sum(sum_e * sum_e - sum_e_sq, axis=1)
        logits = lin + fm
        return logits

    def loss_and_grad(X_batch, y_batch, W_lin, Emb, bias):
        batch = X_batch.shape[0]
        logits = forward(X_batch, W_lin, Emb, bias)
        probs = 1.0 / (1.0 + np.exp(-logits))
        # BCE gradient w.r.t logits
        dlogits = (probs - y_batch) / batch  # (batch,)
        # gradients
        grad_W_lin = np.zeros_like(W_lin)
        grad_Emb = np.zeros_like(Emb)
        grad_bias = np.sum(dlogits)

        # For each feature, accumulate gradients using indexing
        for j in range(d):
            vals = X_batch[:, j]
            # linear gradient: dlogits * 1 for each sample's value
            np.add.at(grad_W_lin[j], vals, dlogits)
            # FM gradient: for each sample, dlogits * (sum_e[f] - e_{j,v,f})
            e = Emb[j, vals]  # (batch, K)
            sum_e = np.zeros((batch, K), dtype=np.float32)
            for jj in range(d):
                sum_e += Emb[jj, X_batch[:, jj]]
            # sum_e - e
            diff = sum_e - e  # (batch, K)
            # multiply by dlogits[:, None]
            grad = dlogits[:, None] * diff  # (batch, K)
            np.add.at(grad_Emb[j], vals, grad)

        # L2 regularization
        grad_W_lin += L2 * W_lin
        grad_Emb += L2 * Emb

        loss = -np.mean(y_batch * np.log(probs + 1e-12) + (1 - y_batch) * np.log(1 - probs + 1e-12))
        return loss, grad_W_lin, grad_Emb, grad_bias

    def evaluate(X_data, y_data, W_lin, Emb, bias):
        logits = forward(X_data, W_lin, Emb, bias)
        probs = 1.0 / (1.0 + np.exp(-logits))
        loss = -np.mean(y_data * np.log(probs + 1e-12) + (1 - y_data) * np.log(1 - probs + 1e-12))
        preds = (probs > 0.5).astype(np.int64)
        acc = np.mean(preds == y_data)
        return loss, acc

    # Phase 1: train on train split with early stopping on validation
    W_lin, Emb, bias = init_params()
    # Adam state
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_E = np.zeros_like(Emb); v_E = np.zeros_like(Emb)
    m_b = 0.0; v_b = 0.0
    t = 0
    best_val_loss = float('inf')
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        perm = rng.permutation(n_train)
        X_shuf = X_train[perm]
        y_shuf = y_train[perm]
        epoch_loss = 0.0
        for s in range(0, n_train, BATCH):
            idx = slice(s, min(s + BATCH, n_train))
            X_batch = X_shuf[idx]
            y_batch = y_shuf[idx]
            loss, gW, gE, gb = loss_and_grad(X_batch, y_batch, W_lin, Emb, bias)
            epoch_loss += loss * len(y_batch)
            t += 1
            # Adam update
            beta1, beta2 = 0.9, 0.999
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            m_E = beta1 * m_E + (1 - beta1) * gE
            v_E = beta2 * v_E + (1 - beta2) * gE * gE
            m_b = beta1 * m_b + (1 - beta1) * gb
            v_b = beta2 * v_b + (1 - beta2) * gb * gb
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            m_E_hat = m_E / (1 - beta1 ** t)
            v_E_hat = v_E / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            W_lin -= LR * m_W_hat / (np.sqrt(v_W_hat) + 1e-8)
            Emb -= LR * m_E_hat / (np.sqrt(v_E_hat) + 1e-8)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)
        epoch_loss /= n_train
        val_loss, val_acc = evaluate(X_val, y_val, W_lin, Emb, bias)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_params = (W_lin.copy(), Emb.copy(), bias)
        elif epoch - best_epoch >= PATIENCE:
            break

    # Phase 2: retrain on full data for best_epoch epochs
    if best_params is None:
        best_params = (W_lin, Emb, bias)
        best_epoch = MAX_EPOCHS
    W_lin, Emb, bias = [p.copy() for p in best_params]
    # Reset Adam state
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_E = np.zeros_like(Emb); v_E = np.zeros_like(Emb)
    m_b = 0.0; v_b = 0.0
    t = 0
    X_full, y_full = X, y
    n_full = n
    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(n_full)
        X_shuf = X_full[perm]
        y_shuf = y_full[perm]
        for s in range(0, n_full, BATCH):
            idx = slice(s, min(s + BATCH, n_full))
            X_batch = X_shuf[idx]
            y_batch = y_shuf[idx]
            loss, gW, gE, gb = loss_and_grad(X_batch, y_batch, W_lin, Emb, bias)
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            m_E = beta1 * m_E + (1 - beta1) * gE
            v_E = beta2 * v_E + (1 - beta2) * gE * gE
            m_b = beta1 * m_b + (1 - beta1) * gb
            v_b = beta2 * v_b + (1 - beta2) * gb * gb
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            m_E_hat = m_E / (1 - beta1 ** t)
            v_E_hat = v_E / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            W_lin -= LR * m_W_hat / (np.sqrt(v_W_hat) + 1e-8)
            Emb -= LR * m_E_hat / (np.sqrt(v_E_hat) + 1e-8)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # Save weights
    magic = 0x464D3132  # "FM12"
    header = struct.pack("<Iiii", magic, d, K, 2)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(W_lin.astype("<f4").tobytes())
        f.write(Emb.astype("<f4").tobytes())
        f.write(np.array([bias], dtype="<f4").tobytes())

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1];
    int K = (int)hd[2];
    int C = (int)hd[3];
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1 + K) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    float *lin = (float *)(wb + 16);
    float *emb = lin + d * 256;
    float *bias = emb + d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = calloc(K, sizeof(float));
    float *sum_e_sq = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias[0];
        memset(sum_e, 0, K * sizeof(float));
        memset(sum_e_sq, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += lin[j * 256 + v];
            float *e = emb + (j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = e[f];
                sum_e[f] += val;
                sum_e_sq[f] += val * val;
            }
        }
        float fm = 0.0f;
        for (int f = 0; f < K; f++) {
            fm += sum_e[f] * sum_e[f] - sum_e_sq[f];
        }
        score += 0.5f * fm;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_e);
    free(sum_e_sq);
    return 0;
}
```