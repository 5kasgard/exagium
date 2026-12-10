<!-- groq openai/gpt-oss-120b status=200 latency=8.76s -->

{
  "1": [
    { "item": "P5c", "why": "Provides token‑F1 accuracy metric to evaluate cheapest accurate proposal." },
    { "item": "P42", "why": "Supplies answer‑quality scoring needed for headroom‑per‑compute calculations." },
    { "item": "P14", "why": "Offers a ready evaluator for cross‑hardware cost‑ranking experiments." }
  ],
  "2": [
    { "item": "P14", "why": "Generates the BEAM QA dataset used in hardware‑cost comparison runs." },
    { "item": "P25", "why": "Creates input files for Gnomon knowledge‑store benchmark." }
  ],
  "3": [
    { "item": "P42", "why": "Creates budgeted view files to measure performance under memory constraints." },
    { "item": "P14", "why": "Provides view‑budget data for hardware‑varying experiments." }
  ],
  "4": [
    { "item": "P42", "why": "Scores view‑budget outputs, enabling headroom analysis across compute budgets." },
    { "item": "P14", "why": "Produces per‑budget quality metrics for hardware ranking tests." }
  ],
  "5": [
    { "item": "P5c", "why": "Implements token‑F1 scoring for LoCoMo proposals, useful for cheap‑accurate checks." },
    { "item": "P42", "why": "Provides accuracy numbers for headroom calculations on LoCoMo tasks." },
    { "item": "P14", "why": "Allows uniform QA scoring across machines in three‑machine test." }
  ],
  "6": [
    { "item": "P14", "why": "Builds LoCoMo QA files needed for multi‑hardware evaluation." },
    { "item": "P25", "why": "Prepares dataset for Gnomon‑based knowledge‑store validation." }
  ],
  "7": [
    { "item": "Q92", "why": "Generates precise file/line counts to verify open findings against repository state." },
    { "item": "P44", "why": "Supplies inventory data to reconcile store debt counts." }
  ],
  "8": [],
  "9": [
    { "item": "P20d", "why": "World definitions can encode work‑shaping policies for splitting oversized tasks." },
    { "item": "P20e", "why": "Provides per‑world routing hints for parallel lane allocation." }
  ],
  "10": [
    { "item": "K210", "why": "Reuses card computation for per‑kind score in new worker/aim implementation." },
    { "item": "P20a", "why": "Creates statistical worker cards directly usable for declared limits." },
    { "item": "P20b", "why": "Provides difficulty/ability estimates for demand‑response modelling." },
    { "item": "P20c", "why": "Enables routing decisions based on card‑derived headroom." },
    { "item": "P20f", "why": "Can be extended to track drift probes per worker." }
  ],
  "11": [
    { "item": "P20b", "why": "Org planner models staffing and demand, fitting item‑response theory." },
    { "item": "P20c", "why": "Implements cascade routing using company hierarchy." },
    { "item": "P20d", "why": "Supports splitting tasks and hand‑offs via organisational policies." },
    { "item": "P20e", "why": "Facilitates parallel lane distribution across free workforce." },
    { "item": "P20f", "why": "Can host weekly drift‑probe scheduling within company schedule." }
  ],
  "12": []
}
