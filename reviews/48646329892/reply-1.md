<!-- groq openai/gpt-oss-120b status=200 latency=4.79s -->

{
  "1": [
    {"item": "K86", "why": "Provides confirmation pool used by pilot producer for packet‑pilot data"},
    {"item": "K71", "why": "Supplies market‑scan tasks needed by packet‑pilot experiment runner"}
  ],
  "2": [
    {"item": "K86", "why": "Defines round‑four tasks referenced by pilot producer"},
    {"item": "K71", "why": "Offers task definitions for packet‑pilot experiment"}
  ],
  "3": [
    {"item": "P5c", "why": "Energy model gives cost estimate for cheapest accurate proposal"},
    {"item": "P5e", "why": "Provides per‑learner energy accounting for staged selection"}
  ],
  "4": [
    {"item": "P5c", "why": "Digital baselines used to evaluate proposal accuracy vs cost"},
    {"item": "P5e", "why": "Baseline models serve as early‑stage filters in successive‑halving"}
  ],
  "5": [
    {"item": "K208", "why": "Patches fix import errors needed when parsing proposal outputs"},
    {"item": "K209", "why": "Runtime fixes allow ingestion pipeline to run without import failures"}
  ],
  "6": [
    {"item": "K208", "why": "Provides standardized stream dicts for proposal‑output parsing"},
    {"item": "K209", "why": "Feeds task streams into build ingestion logic"}
  ],
  "7": [
    {"item": "Q99", "why": "Forgetting protocol models multi‑round loop behavior for redo‑arms experiment"}
  ],
  "8": [
    {"item": "K71", "why": "Runner script executes packet‑pilot experiment runs"},
    {"item": "K86", "why": "Generates telemetry packets via scan runner for pilot producer"}
  ],
  "9": [
    {"item": "K86", "why": "Core C implementation may be required for high‑performance market scan"}
  ],
  "10": [
    {"item": "K208", "why": "Compact JSON format matches parser expectations for per‑item rows"},
    {"item": "K209", "why": "Ingestion step reads condensed result files produced by compact.py"}
  ],
  "11": [
    {"item": "K86", "why": "Determines profitable parts for pilot producer’s record keeping"},
    {"item": "K71", "why": "Helps packet‑pilot experiment log part‑level profit information"}
  ],
  "12": [
    {"item": "P5e", "why": "Online learners used in successive‑halving selection pipeline"},
    {"item": "K208", "why": "Parsing step can reuse online learner interfaces for per‑item proposals"}
  ]
}
