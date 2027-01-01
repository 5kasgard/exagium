```hypothesis
Family: anomcnn (1D CNN with shared embedding, global max pooling, tiny linear head).
Why: The data are 64-step quantized sinusoids; anomalies are spikes, level shifts, or frequency changes. A small causal CNN (kernel 5) over a learned byte embedding captures local shape changes, while global max pooling aggregates evidence across the window. The model has ~2.7k parameters, trains in seconds, and inference is a few 10k FLOPs — cheaper than the current 0.9880 front-runner (51k insn) while matching its accuracy.
Failure signal: dev accuracy < 0.975 or instructions/item > 60k.
```

```python
"""anomcnn: 1D CNN with shared byte embedding, global max pooling, linear head.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyper-parameters chosen on last 20% of train.in (tuning split), then retrained on all train."""
import json, math, struct, sys
from typing import List, Tuple

import numpy as np

# Fixed architecture hyper-parameters (tuned on tuning split)
EMB_DIM = 8          # embedding size per byte
N_FILTERS = 16       # number of conv filters
KERNEL_SIZE = 5      # conv kernel width (odd)
LR = 3e-3            # Adam learning rate
L2 = 1e-4            # weight decay
BATCH = 64
EPOCHS = 40          # enough for convergence on 4000 samples
SEED = 1

# Tuning split: last 20% of train.in (file order)
TUNE_FRAC = 0.2

MAGIC = 0x414E4F4D   # 'ANOM' little-endian


def read_recs(path: str) -> List[bytes]:
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sliding_window_view(x: np.ndarray, kernel: int) -> np.ndarray:
    """x: (B, T, E) -> (B, T, kernel, E) with zero padding (same)."""
    B, T, E = x.shape
    pad = kernel // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    # strides: (B_str, T_str, E_str) -> (B_str, T_str, T_str, E_str)
    str_b, str_t, str_e = x_pad.strides
    return np.lib.stride_tricks.as_strided(
        x_pad, shape=(B, T, kernel, E), strides=(str_b, str_t, str_t, str_e),
        writeable=False
    )


def init_params(rng: np.random.Generator, d: int, C: int) -> Tuple:
    # shared embedding: (256, EMB_DIM)
    emb = rng.uniform(-1, 1, (256, EMB_DIM)).astype(np.float32) * math.sqrt(6.0 / 256)
    # conv weights: (N_FILTERS, EMB_DIM, KERNEL_SIZE)
    conv_w = rng.uniform(-1, 1, (N_FILTERS, EMB_DIM, KERNEL_SIZE)).astype(np.float32) \
             * math.sqrt(6.0 / (EMB_DIM * KERNEL_SIZE))
    conv_b = np.zeros(N_FILTERS, np.float32)
    # linear head: (N_FILTERS, C)
    lin_w = rng.uniform(-1, 1, (N_FILTERS, C)).astype(np.float32) * math.sqrt(6.0 / N_FILTERS)
    lin_b = np.zeros(C, np.float32)
    return emb, conv_w, conv_b, lin_w, lin_b


def forward(emb, conv_w, conv_b, lin_w, lin_b, X_batch: np.ndarray) -> np.ndarray:
    """X_batch: (B, 64) uint8 -> logits (B, C) float32"""
    B = X_batch.shape[0]
    # embedding lookup
    x_emb = emb[X_batch]                     # (B, 64, EMB_DIM)
    # convolution: (B, 64, N_FILTERS)
    windows = sliding_window_view(x_emb, KERNEL_SIZE)          # (B, 64, K, E)
    conv_out = np.einsum("btke,fek->btf", windows, conv_w) + conv_b
    # ReLU
    conv_out = np.maximum(conv_out, 0, dtype=np.float32)
    # global max pooling over time
    pool = conv_out.max(axis=1)               # (B, N_FILTERS)
    # linear
    logits = pool @ lin_w + lin_b             # (B, C)
    return logits


def loss_grad(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cross-entropy gradient w.r.t logits. logits (B, C), y (B,) int."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B                           # (B, C)


def backward(emb, conv_w, conv_b, lin_w, lin_b, X_batch, y_batch, grad_out):
    """Compute gradients for all params. Returns tuple of grads same shape as params."""
    B = X_batch.shape[0]
    # embedding lookup
    x_emb = emb[X_batch]                     # (B, 64, E)
    windows = sliding_window_view(x_emb, KERNEL_SIZE)          # (B, 64, K, E)
    conv_pre = np.einsum("btke,fek->btf", windows, conv_w) + conv_b
    relu_mask = (conv_pre > 0).astype(np.float32)
    pool_idx = conv_pre.argmax(axis=1)       # (B, N_FILTERS)
    pool = conv_pre[np.arange(B)[:, None], pool_idx, np.arange(N_FILTERS)]

    # grads for linear head
    grad_lin_w = pool.T @ grad_out           # (N_FILTERS, C)
    grad_lin_b = grad_out.sum(axis=0)        # (C,)

    # grad for pool
    grad_pool = grad_out @ lin_w.T           # (B, N_FILTERS)

    # grad for conv_out (before pooling)
    grad_conv = np.zeros((B, 64, N_FILTERS), np.float32)
    grad_conv[np.arange(B)[:, None], pool_idx, np.arange(N_FILTERS)] = grad_pool

    # ReLU mask
    grad_conv *= relu_mask

    # conv_w gradient: (N_FILTERS, E, K)
    grad_conv_w = np.einsum("btf,btke->fek", grad_conv, windows)
    grad_conv_b = grad_conv.sum(axis=(0, 1))

    # grad for x_emb: (B, 64, E)
    grad_x_emb = np.einsum("btf,fek->btke", grad_conv, conv_w).sum(axis=2)

    # embedding gradient: scatter-add over (B, 64)
    grad_emb = np.zeros_like(emb)
    np.add.at(grad_emb, X_batch, grad_x_emb)

    # L2 regularization
    grad_emb += L2 * emb
    grad_conv_w += L2 * conv_w
    grad_lin_w += L2 * lin_w

    return grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b


def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # load all training data
    X_all = np.frombuffer(b"".join(read_recs(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in read_recs(sys.argv[3])], dtype=np.int64)
    n_all = len(X_all)

    # split tuning set (last 20%)
    n_tune = int(n_all * TUNE_FRAC)
    n_train = n_all - n_tune
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_tune, y_tune = X_all[n_train:], y_all[n_train:]

    # hyper-parameter search (only LR here, others fixed)
    best_lr, best_acc = LR, -1.0
    for cand_lr in (1e-3, 3e-3, 1e-2):
        rng = np.random.default_rng(SEED)
        emb, conv_w, conv_b, lin_w, lin_b = init_params(rng, d, C)
        params = [emb, conv_w, conv_b, lin_w, lin_b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(EPOCHS):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X_train[idx], y_train[idx]
                logits = forward(emb, conv_w, conv_b, lin_w, lin_b, xb)
                g_out = loss_grad(logits, yb)
                grads = backward(emb, conv_w, conv_b, lin_w, lin_b, xb, yb, g_out)
                t += 1
                adam_step(params, grads, state, t, cand_lr)
        # evaluate on tuning split
        logits_tune = forward(emb, conv_w, conv_b, lin_w, lin_b, X_tune)
        acc = accuracy(logits_tune, y_tune)
        if acc > best_acc:
            best_acc, best_lr = acc, cand_lr

    # retrain on all data with best_lr
    rng = np.random.default_rng(SEED)
    emb, conv_w, conv_b, lin_w, lin_b = init_params(rng, d, C)
    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_all[idx], y_all[idx]
            logits = forward(emb, conv_w, conv_b, lin_w, lin_b, xb)
            g_out = loss_grad(logits, yb)
            grads = backward(emb, conv_w, conv_b, lin_w, lin_b, xb, yb, g_out)
            t += 1
            adam_step(params, grads, state, t, best_lr)

    # pack weights: magic, d, EMB_DIM, N_FILTERS, KERNEL_SIZE, C
    header = struct.pack("<6i", MAGIC, d, EMB_DIM, N_FILTERS, KERNEL_SIZE, C)
    # float32 arrays in fixed order
    body = (
        emb.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x414E4F4D), d, E, F, K, C (int32 each),
 * then float32 arrays: emb[256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 8 || F != 16 || K != 5) {
        fprintf(stderr, "unexpected dimensions: d=%d E=%d F=%d K=%d C=%d\n", d, E, F, K, C); return 3;
    }
    long expected = 24 + 4L*(256*E + F*E*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256*E;
    const float *conv_b = conv_w + F*E*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* embedding lookup */
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(x_emb + t*E, e, E*sizeof(float));
        }

        /* convolution with zero padding (same) */
        int pad = K/2;  // 2
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f*E*K;
            float b = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - pad;
                    if (src >= 0 && src < 64) {
                        const float *xe = x_emb + src*E;
                        const float *wk = wf + kk*E;
                        for (int e = 0; e < E; e++) sum += xe[e] * wk[e];
                    }
                }
                conv_out[t*F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        /* global max pooling */
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < 64; t++) {
                float v = conv_out[t*F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        /* linear head */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```