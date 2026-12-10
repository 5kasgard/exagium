<!-- groq openai/gpt-oss-120b status=200 latency=4.07s -->

{
  "1": [
    {"item": "P25", "why": "Provides Gnomon answer generation useful for testing it as the Forge's knowledge store"},
    {"item": "K208", "why": "Produces JSON rows that can be parsed into store rows"},
    {"item": "K209", "why": "Creates per‑item outputs compatible with the ingest pipeline"}
  ],
  "2": [
    {"item": "P25", "why": "Bench for comparing own‑history labels, useful for store validation"},
    {"item": "K208", "why": "Outputs structured labels that can be parsed"},
    {"item": "K209", "why": "Feeds label data into the build ingest step"}
  ],
  "3": [
    {"item": "P25", "why": "Runs multi‑invariant checks on ConvoMem, a core Gnomon feature"},
    {"item": "K208", "why": "Generates invariant‑checking results suitable for parsing"},
    {"item": "K209", "why": "Allows ingestion of invariant metrics into the store"}
  ],
  "4": [
    {"item": "P25", "why": "Evaluates arm recall without model calls, testing Gnomon as a knowledge store"},
    {"item": "K208", "why": "Creates ranking tables that can be parsed"},
    {"item": "K209", "why": "Ingests arm‑level recall data into build"}
  ],
  "5": [
    {"item": "P25", "why": "Bench for view‑level text extraction, relevant to Gnomon store usage"},
    {"item": "K208", "why": "Outputs view windows that map to store rows"},
    {"item": "K209", "why": "Feeds view data into the store ingestion step"}
  ],
  "6": [
    {"item": "P25", "why": "Runs multi‑evaluation pipeline, useful for end‑to‑end Gnomon testing"},
    {"item": "K208", "why": "Produces evaluation tables parsable by store code"},
    {"item": "K209", "why": "Allows ingestion of multi‑eval results"}
  ],
  "7": [
    {"item": "P25", "why": "Scores situation cues, a concrete Gnomon metric for the knowledge store"},
    {"item": "K208", "why": "Generates cue‑coverage JSON for parsing"},
    {"item": "K209", "why": "Enables storing cue scores"}
  ],
  "8": [
    {"item": "P25", "why": "Aggregates session‑economy metrics, helpful for measuring Gnomon store behavior"},
    {"item": "K208", "why": "Produces aggregated rows usable by the parser"},
    {"item": "K209", "why": "Supports ingesting session‑level summaries"}
  ],
  "9": [
    {"item": "P25", "why": "Tests whether view answers predict reader answers, a direct Gnomon store validation"},
    {"item": "K208", "why": "Outputs F1 scores that can be parsed"},
    {"item": "K209", "why": "Allows storing prediction metrics"}
  ],
  "10": [
    {"item": "P25", "why": "Provides a baseline embedder for Gnomon, useful when evaluating store embeddings"},
    {"item": "K208", "why": "Generates embedding vectors that can be parsed"},
    {"item": "K209", "why": "Enables ingest of embedding results"}
  ],
  "11": [
    {"item": "P25", "why": "Live loop benchmark exercises Gnomon memory, directly relevant to store testing"},
    {"item": "K208", "why": "Produces live‑run logs parsable as rows"},
    {"item": "K209", "why": "Feeds live loop outcomes into the store"}
  ],
  "12": [
    {"item": "P25", "why": "Reach benchmark tests Gnomon query routing, key for knowledge‑store functionality"},
    {"item": "K208", "why": "Outputs reach metrics suitable for parsing"},
    {"item": "K209", "why": "Allows ingestion of reach results"}
  ]
}
