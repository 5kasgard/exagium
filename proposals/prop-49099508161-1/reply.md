```hypothesis
We propose label-charcnn: a character-level CNN with learned embeddings, 1D convolutions, and global max pooling. The 16-byte context is embedded into dense vectors, processed by a convolutional layer (kernel size 3) to capture local n-gram patterns, then pooled to a fixed-size representation for classification. This architecture learns distributed representations and non-linear feature combinations that should surpass the interpolated Kneser-Ney baseline (0.5157) by modeling higher-order interactions while remaining computationally cheap (small kernel, no recurrence). If dev accuracy does not exceed 0.5157, the model is likely underfitting (insufficient capacity/epochs) or overfitting (small data, need stronger regularization).
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on the tuning split offline)
EMBED_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZE = 3
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # Build byte -> class index mapping (0..64)
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    N = X_bytes.shape[0]

    # Map to class indices
    X = byte_to_class[X_bytes]          # (N, d) values 0..64
    y = byte_to_class[y_bytes]          # (N,) values 0..64

    # Split: last 20% for tuning
    tune_size = N // 5
    train_idx = np.arange(N - tune_size)
    tune_idx = np.arange(N - tune_size, N)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embedding: (65, E)
    E = EMBED_DIM
    F = NUM_FILTERS
    K = KERNEL_SIZE
    scale_emb = 0.01
    emb = (rng.normal(0, scale_emb, (65, E))).astype(np.float32)
    # conv weights: (F, K, E)
    scale_conv = math.sqrt(2.0 / (K * E))
    conv_w = (rng.normal(0, scale_conv, (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # fc weights: (F, C)
    scale_fc = math.sqrt(2.0 / F)
    fc_w = (rng.normal(0, scale_fc, (F, C))).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch, training=True):
        """Returns logits (B, C), and cache for backward if training."""
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        x_emb = emb[X_batch]  # fancy indexing works
        # Conv1d: (B, d-K+1, F)
        L = d - K + 1
        conv_out = np.zeros((B, L, F), dtype=np.float32)
        for f in range(F):
            for i in range(L):
                # x_emb[:, i:i+K, :] shape (B, K, E)
                # conv_w[f] shape (K, E)
                conv_out[:, i, f] = np.sum(x_emb[:, i:i+K, :] * conv_w[f], axis=(1,2)) + conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time: (B, F)
        pool_out = np.max(relu_out, axis=1)
        # Linear
        logits = pool_out @ fc_w + fc_b  # (B, C)
        if training:
            cache = (x_emb, conv_out, relu_out, pool_out)
            return logits, cache
        return logits, None

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        # Loss
        log_probs = np.log(probs[np.arange(B), y_batch] + 1e-12)
        loss = -np.mean(log_probs)
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Backprop through linear
        x_emb, conv_out, relu_out, pool_out = cache
        dfc_w = pool_out.T @ dlogits  # (F, C)
        dfc_b = np.sum(dlogits, axis=0)  # (C,)
        dpool = dlogits @ fc_w.T  # (B, F)
        # Backprop through max pool
        drelu = np.zeros_like(relu_out)  # (B, L, F)
        # For each batch and filter, find max positions
        max_pos = np.argmax(relu_out, axis=1)  # (B, F)
        for b in range(B):
            for f in range(F):
                drelu[b, max_pos[b, f], f] = dpool[b, f]
        # Backprop through ReLU
        dconv = drelu * (conv_out > 0)
        # Backprop through conv
        demb = np.zeros_like(x_emb)  # (B, d, E)
        dconv_w = np.zeros_like(conv_w)  # (F, K, E)
        dconv_b = np.zeros_like(conv_b)  # (F,)
        for f in range(F):
            for i in range(L):
                # dconv[:, i, f] shape (B,)
                # gradient for conv_w[f]
                dconv_w[f] += np.sum(dconv[:, i, f][:, None, None] * x_emb[:, i:i+K, :], axis=0)
                dconv_b[f] += np.sum(dconv[:, i, f])
                # gradient for embeddings
                demb[:, i:i+K, :] += dconv[:, i, f][:, None, None] * conv_w[f]
        # L2 regularization gradients
        dfc_w += L2 * fc_w
        dfc_b += L2 * fc_b
        dconv_w += L2 * conv_w
        dconv_b += L2 * conv_b
        demb += L2 * x_emb  # but embeddings are shared, we need to accumulate per class
        # Since embeddings are looked up, we need to scatter demb back to emb matrix.
        # demb has shape (B, d, E). We'll compute grad for each class index.
        demb_flat = demb.reshape(-1, E)
        X_flat = X_batch.reshape(-1)
        # Use np.add.at for unsorted segment sum
        demb_grad = np.zeros_like(emb)
        np.add.at(demb_grad, X_flat, demb_flat)
        grads = [demb_grad, dconv_w, dconv_b, dfc_w, dfc_b]
        return loss, grads

    def evaluate(X_data, y_data):
        correct = 0
        total = 0
        for s in range(0, len(X_data), BATCH):
            xb = X_data[s:s+BATCH]
            yb = y_data[s:s+BATCH]
            logits, _ = forward(xb, training=False)
            pred = np.argmax(logits, axis=1)
            correct += np.sum(pred == yb)
            total += len(yb)
        return correct / total

    # Training loop with early stopping on tuning set
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        perm = rng.permutation(len(X_train))
        X_train_shuf = X_train[perm]
        y_train_shuf = y_train[perm]
        epoch_loss = 0.0
        num_batches = 0
        for s in range(0, len(X_train_shuf), BATCH):
            xb = X_train_shuf[s:s+BATCH]
            yb = y_train_shuf[s:s+BATCH]
            logits, cache = forward(xb, training=True)
            loss, grads = loss_and_grad(logits, yb, cache)
            epoch_loss += loss
            num_batches += 1
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Evaluate on tuning set
        tune_acc = evaluate(X_tune, y_tune)
        if tune_acc > best_acc:
            best_acc = tune_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full dataset for best_epoch + 1 epochs (since epoch is 0-indexed)
    # Reinitialize parameters
    emb = (rng.normal(0, scale_emb, (65, E))).astype(np.float32)
    conv_w = (rng.normal(0, scale_conv, (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = (rng.normal(0, scale_fc, (F, C))).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        perm = rng.permutation(N)
        X_shuf = X[perm]
        y_shuf = y[perm]
        for s in range(0, N, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            logits, cache = forward(xb, training=True)
            loss, grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights for inference
    # Magic: 0x434E4E43 ("CNNC" little-endian)
    # Order: magic, d, E, F, K, C, mapping[256], emb[65*E], conv_w[F*K*E], conv_b[F], fc_w[F*C], fc_b[C]
    mapping_bytes = byte_to_class.tobytes()  # 256 bytes
    emb_bytes = emb.astype("<f4").tobytes()
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    fc_w_bytes = fc_w.astype("<f4").tobytes()
    fc_b_bytes = fc_b.astype("<f4").tobytes()

    header = struct.pack("<6i", 0x434E4E43, d, E, F, K, C)
    out = header + mapping_bytes + emb_bytes + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 24 || hd[0] != 0x434E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    // Expected weight size:
    // header 24 bytes + mapping 256 + emb 65*E*4 + conv_w F*K*E*4 + conv_b F*4 + fc_w F*C*4 + fc_b C*4
    long expected = 24 + 256
        + (long)65 * E * 4
        + (long)F * K * E * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *mapping = wb + 24;
    float *emb = (float *)(wb + 24 + 256);
    float *conv_w = emb + 65 * E;
    float *conv_b = conv_w + (long)F * K * E;
    float *fc_w = conv_b + F;
    float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers
    float *x_emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            unsigned char byte_val = xi[j];
            unsigned char cls = mapping[byte_val];
            if (cls == 255) { fprintf(stderr, "unknown byte value %d at item %ld pos %d\n", byte_val, i, j); return 3; }
            const float *emb_row = emb + (size_t)cls * E;
            memcpy(x_emb + j * E, emb_row, E * sizeof(float));
        }

        // Conv1d + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *fw = conv_w + (long)f * K * E;
            float fb = conv_b[f];
            for (int l = 0; l < L; l++) {
                float sum = fb;
                for (int kk = 0; kk < K; kk++) {
                    const float *x_row = x_emb + (l + kk) * E;
                    const float *w_row = fw + kk * E;
                    for (int e = 0; e < E; e++) {
                        sum += x_row[e] * w_row[e];
                    }
                }
                conv_out[l * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int l = 0; l < L; l++) {
                float v = conv_out[l * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * fc_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```