<!-- groq openai/gpt-oss-120b status=200 latency=4.59s -->

{
  "1": [],
  "2": [
    {"item": "K71", "why": "Uses ARC‑5 controller for packet pilot experiment"},
    {"item": "K86", "why": "Pilot producer relies on process stage‑gate logic"}
  ],
  "3": [],
  "4": [
    {"item": "K215", "why": "Stores reviewer redo reason in provenance graph"},
    {"item": "Q149", "why": "Persists rejection reason via derivation tracking"},
    {"item": "K218", "why": "Archive/merge rule needs provenance roots"},
    {"item": "K219", "why": "Parsers for workflow evidence use provenance entities"}
  ],
  "5": [],
  "6": [
    {"item": "P26c", "why": "Provides calibration registry for routing decisions"}
  ],
  "7": [
    {"item": "K212", "why": "Defines GPU trigger rule using resource dimensions"},
    {"item": "K213", "why": "Records per‑run cost ladder with multidimensional accounting"},
    {"item": "K214", "why": "Reports GPU‑qualifying items based on resource metrics"},
    {"item": "Q101", "why": "Routes experiments to GPU when measured cost justifies"},
    {"item": "Q148", "why": "Encodes published GPU qualification criteria"},
    {"item": "Q150", "why": "Determines when batch‑parallel jobs use GPU via cost model"}
  ],
  "8": [
    {"item": "P26c", "why": "Implements heterogeneous routing needed for calibration"},
    {"item": "Q101", "why": "Routes experiments to GPU only after cost/time check"},
    {"item": "Q150", "why": "Routes batch‑parallel numeric experiments based on workload shape"}
  ],
  "9": [],
  "10": [],
  "11": [
    {"item": "P26e", "why": "Search fabric supplies discriminating‑test planner"}
  ],
  "12": [
    {"item": "Q69", "why": "Provides security checks for attacker‑calibrated jailbreak"},
    {"item": "Q62", "why": "Supports confine mode sandbox validation"},
    {"item": "Q63", "why": "Helps trust‑layer fixes for merge conflicts"},
    {"item": "Q65", "why": "Aids loop and sandbox contention detection"}
  ]
}
