```hypothesis
anomlin: logistic regression on raw bytes plus seven global window statistics (mean, variance, max adjacent diff, half-shift, diff energy, zero-crossing rate, lag-1 autocorrelation).
Normal windows are smooth sinusoids; spikes, level shifts and frequency changes create large nonlinear deviations in these statistics that a pure per-byte linear model (label-linear) misses.
Success: dev accuracy clearly above label-linear (~0.96), ideally >=0.975, at per-item cost far below feat-mlp (~500k instr), targeting the accuracy-cost front (<10k instr).
```

```python
import json, struct, sys
import numpy as np

MAGIC = 0x414E4F4D  # 'ANOM'
N_G = 7


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def global_feats(X):
    x = X.astype(np.float64)
    mean = x.mean(axis=1, keepdims=True)
    dev = x - mean
    var = (dev * dev).mean(axis=1, keepdims=True)
    d = np.abs(np.diff(x, axis=1))
    mad = d.max(axis=1, keepdims=True)
    diff_energy = (d * d).sum(axis=1, keepdims=True)
    half_shift = x[:, 32:].mean(axis=1, keepdims=True) - x[:, :32].mean(axis=1, keepdims=True)
    zc = ((dev[:, :-1] * dev[:, 1:]) < 0).sum(axis=1, keepdims=True) / 63.0
    num = (dev[:, :-1] * dev[:, 1:]).sum(axis=1, keepdims=True)
    den = (dev * dev).sum(axis=1, keepdims=True) + 1e-12
    lag1 = num / den
    return np.concatenate([mean, var, mad, half_shift, diff_energy, zc, lag1], axis=1)


def fit_gd(Fs, y, lr, L2, epochs):
    n, k = Fs.shape
    w = np.zeros(k, np.float64)
    b = 0.0
    for _ in range(epochs):
        z = np.clip(Fs @ w + b, -60.0, 60.0)
        p = 1.0 / (1.0 + np.exp(-z))
        r = p - y
        grad_w = (Fs.T @ r) / n + 2.0 * L2 * w
        grad_b = float(r.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def accuracy(Fs, y, w, b):
    return float(((Fs @ w + b) > 0.0).astype(np.int64) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    D = int(card["input"]["bytes"])
    C = int(card["classes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = np.concatenate([X.astype(np.float64), global_feats(X)], axis=1)
    k = F.shape[1]
    # tuning split: last 20% of train.in in file order
    n_tr = int(round(0.8 * n))
    F_tr, y_tr = F[:n_tr], y[:n_tr]
    F_va, y_va = F[n_tr:], y[n_tr:]
    mu_tr = F_tr.mean(axis=0)
    sd_tr = F_tr.std(axis=0)
    sd_tr[sd_tr == 0.0] = 1.0
    Fs_tr = (F_tr - mu_tr) / sd_tr
    Fs_va = (F_va - mu_tr) / sd_tr
    best_key, best = None, (0.05, 1e-4, 200)
    for lr in (0.05, 0.1, 0.2):
        for L2 in (1e-5, 1e-4, 1e-3):
            for epochs in (200, 500):
                w, b = fit_gd(Fs_tr, y_tr, lr, L2, epochs)
                a = accuracy(Fs_va, y_va, w, b)
                key = (a, -epochs)
                if best_key is None or key > best_key:
                    best_key, best = key, (lr, L2, epochs)
    lr, L2, epochs = best
    # retrain on all of train
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Fs = (F - mu) / sd
    w, b = fit_gd(Fs, y, lr, L2, epochs)
    # convert standardized coefficients back to raw-feature coefficients
    a = (w[:D] / sd[:D]).astype(np.float32)
    cg = (w[D:] / sd[D:]).astype(np.float32)
    bias = np.float32(float(b) - float((w[:D] * mu[:D] / sd[:D]).sum()) -
                      float((w[D:] * mu[D:] / sd[D:]).sum()))
    out = struct.pack("<4i", MAGIC, D, N_G, C)
    out += a.tobytes() + cg.tobytes() + bias.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomlin: linear on raw bytes plus seven global window statistics.
   ./infer weights.bin in.rec N   (C11, libc/libm only, -ffp-contract=off) */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read