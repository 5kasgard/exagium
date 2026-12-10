<!-- groq openai/gpt-oss-120b status=200 latency=4.83s -->

{
  "1": [
    {"item": "K212", "why": "Reuse pricing and tier logic to decide GPU trigger purely from cost metrics"},
    {"item": "K213", "why": "Adapt plan cost calculations for GPU ladder and per‑run cost recording"},
    {"item": "P20a", "why": "Provides worker cards: price, tier, record fields map to plan's model staff data"},
    {"item": "P20c", "why": "Routing by cards can use plan's tier_of and outcomes for expert selection"},
    {"item": "P20d", "why": "Shape work to fit worker using plan's split‑work and price optimisation"},
    {"item": "P20f", "why": "Drift probes can log price‑tier performance via plan’s outcome tracking"}
  ],
  "2": [],
  "3": [
    {"item": "K208", "why": "Forms define per‑item proposal schema for parsing into store rows"},
    {"item": "K209", "why": "Ingestion logic can reuse Form‑based validation and stage design"},
    {"item": "P12", "why": "Composition cascades map to Form dials for cheap‑first, expensive‑later flow"},
    {"item": "P13", "why": "Tool‑making pipeline mirrors Form‑based spec‑card → checker construction"}
  ],
  "4": [
    {"item": "K214", "why": "Events can emit GPU‑qualifying items without launching, enabling pure reporting"},
    {"item": "Q93", "why": "Workflow evidence table can be built from Event records of runs and triggers"}
  ],
  "5": [
    {"item": "P42", "why": "rank_of concept supplies headroom‑per‑compute ranking used in aim decisions"},
    {"item": "P22", "why": "Information‑per‑cost ordering directly uses rank_of calculations"},
    {"item": "P14", "why": "Cost ranking across architectures can be derived from rank_of metric"}
  ],
  "6": [
    {"item": "Q92", "why": "verify script recomputes numbers to close open findings"},
    {"item": "Q95", "why": "Bench verify measures ops code added vs measured results weekly"},
    {"item": "Q96", "why": "Installable measuring core can be exercised via verify’s audit runs"}
  ],
  "7": [
    {"item": "P38", "why": "Workqueue rendering and ordering checks expose backlog‑to‑free‑worker imbalance"}
  ],
  "8": [
    {"item": "P20f", "why": "Neuron usage logs supply data for drift probes per worker"},
    {"item": "Q101", "why": "GPU routing rule can query neuron‑guard logs for cost justification"}
  ],
  "9": [
    {"item": "Q99", "why": "Parallel runner can speed multi‑round loop experiments for redo_arms"}
  ],
  "10": [
    {"item": "K196", "why": "Boot run provides template for executing minif2f_lean_version1 experiment"},
    {"item": "K217", "why": "Redo_arms experiment can reuse boot’s packet, grading, and cost handling"},
    {"item": "K189", "why": "Lost‑push retry logic can be implemented using boot’s run‑retry wrapper"}
  ],
  "11": [],
  "12": []
}
