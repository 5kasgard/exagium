# kaggle/: the Forge's GPU lane

Runs one job on Kaggle's free GPUs and saves its output to `router-runs/kaggle/<job>/<run id>/`.

- **How:** dispatch `.github/workflows/kaggle.yml` with `job=<name>` (and `dry=0` once a dry run has passed).
  `kaggle/run.py` pushes `kaggle/jobs/<name>/script.py` as a private kernel (GPU and internet on), polls it, and
  downloads what it wrote to `/kaggle/working`. A job's optional `prepare.py` writes its input, embedded into the script
  at push time (Kaggle uploads only the code file).
- **Free allowance:** a floating weekly GPU quota (commonly about 30 h; Kaggle shows it in account settings) and 12 h per
  session (Kaggle notebook docs, quoted by gpuperhour.com 2026-09-21). Default accelerator `NvidiaTeslaT4` = 2 x T4,
  32 GB in all. The account must be phone-verified for GPU and internet.
- **Keys:** repo secrets `KAGGLE_USERNAME` and `KAGGLE_API_KEY` (keys-probe: 200 on 2026-12-05, run 47499507138).
- **Why Kaggle first** (free-hardware survey, 2026-12-08): it is the free option that runs long jobs unattended through an
  API. Colab's free tier has no published limits and ends non-notebook use; Hugging Face ZeroGPU gives free accounts 5
  GPU-minutes a day; Lightning AI's free credits became a one-time grant; Modal's $30 a month needs a card on file.

Jobs: `prover_timing` (P34): tokens per second and output length of Goedel-Prover-V2-8B on T4 x2, on 5 fixed miniF2F
dev statements; proofs are checked later by the jailed Lean checker (K147), not on Kaggle.
