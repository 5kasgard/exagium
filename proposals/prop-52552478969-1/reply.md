```hypothesis
Family label-spec: logistic regression on 11 spectral/residual features per 64-sample window.
Noisy sinusoids concentrate energy in one DFT bin with tiny fit residual; spikes, level shifts,
steps and mid-window frequency changes show up as mean/DC shift, large max deviation or step,
low peak/total ratio, low flatness or large residual energy. Features are standardized and
scored by deterministic full-batch gradient descent; the threshold is tuned on the last-20%
tuning split, then refit on all train. Expect dev accuracy ~0.99 (above label-linear) at far
lower cost per item than feat-mlp. Fails if it does not beat label-linear on dev or match it
cheaper.
```
```python
import json, struct, sys
import numpy as np

LR, L2, EPOCHS = 0.1, 1e-4, 10000
TUNE = 0.2


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        if i + 4 + k > len(data):
            raise ValueError("truncated records")
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = s.shape[0]
    t = np.arange(64, dtype=np.float64)
    mu = s.mean(axis=1)
    sd = s.std(axis=1)
    dev = s - mu[:, None]
    maxdev = np.abs(dev).max(axis=1)
    maxdiff = np.abs(np.diff(s, axis=1)).max(axis=1)
    k = np.arange(33, dtype=np.float64)[:, None]
    ang = (2.0 * np.pi * (k @ t[None, :])) / 64.0
    re = s @ np.cos(ang)
    im = -(s @ np.sin(ang))
    mag2 = re * re + im * im
    total = mag2.sum(axis=1)
    dc = mag2[:, 0]
    pidx = mag2.argmax(axis=1)
    peak = mag2[np.arange(n), pidx]
    ratio = peak / (total + 1e-9)
    geo = np.exp(np.log(mag2 + 1e-9).mean(axis=1))
    flat = geo / (total / 33.0 + 1e-9)
    resid = total - peak
    hf = mag2[:, 16:].sum(axis=1) / (total + 1e-9)
    return np.stack([mu, sd, maxdev, maxdiff, maxdev / (sd + 1e-9), dc, peak,
                     ratio, flat, resid, hf], axis=1)


def fit(Z, y, w, b):
    n = Z.shape[0]
    pos = (y == 1).sum()
    neg = n - pos
    wp = n / (2.0 * pos) if pos else 1.0
    wn = n / (2.0 * neg) if neg else 1.0
    sw = np.where(y == 1, wp, wn)
    for _ in range(EPOCHS):
        score = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(score, -60.0, 60.0)))
        err = p - (y == 1)
        gw = (Z.T @ (err * sw)) / n + L2 * w
        w -= LR * gw
        b -= LR * err.mean()
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    nt = max(1, int(round(TUNE * n)))
    nn = n - nt
    F = features(X)
    fmean = F[:nn].mean(axis=0)
    fstd = F[:nn].std(axis=0)
    fstd[fstd < 1e-9] = 1.0
    Z = (F - fmean) / fstd
    w, b = fit(Z[:nn], y[:nn], np.zeros(Z.shape[1], dtype=np.float64), 0.0)
    score = Z[nn:] @ w + b
    ss = np.sort(score)
    yt = y[nn:]
    cands = np.concatenate(([ss[0] - 1.0], (ss[:-1] + ss[1:]) * 0.5, [ss[-1] + 1.0]))
    best_thr, best_acc = 0.0, -1.0
    for thr in cands:
        acc = ((score >= thr).astype(np.int64) == yt).mean()
        if acc > best_acc + 1e-12:
            best_acc, best_thr = acc, float(thr)
    w, b = fit(Z, y, np.zeros(Z.shape[1], dtype=np.float64), 0.0)
    out = struct.pack("<2i", 0x53504543, Z.shape[1])
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", float(b)) + struct.pack("<f", best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Spectral-residual logistic regression for anomaly windows: ./infer weights.bin in.rec N
 * Weights: magic 0x53504543, nfeat=11, float32 fmean[11], fstd[11], w[11], float32 b, float32 thr.
 * Features: mean, std, max|x-mean|, max|diff|, max|x-mean|/std, DC |X|^2, peak |X|^2, peak/total,
 * spectral flatness, residual energy (total - peak), high-frequency energy ratio.
 * Output: one byte class index per input record (score >= thr ? 1 : 0). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit