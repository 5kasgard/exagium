<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=109.89s -->

{
  "1": [
    {"item": "P39", "why": "DocumentIR and source-traceable carving for exporting claude.ai docs with provenance"},
    {"item": "P7f", "why": "DocumentNode/DocumentIR for restructuring full text into queryable store"},
    {"item": "P26g", "why": "SourceRegion and DocumentIRRegistry for tracking independent supporting sources across documents"},
    {"item": "Q93", "why": "CarvingProposal and deterministic parsing for workflow evidence from text references"}
  ],
  "2": [
    {"item": "P20f", "why": "DriftMonitor and DriftReport directly implement weekly canary drift probes per worker"},
    {"item": "Q100", "why": "DriftBaseline distinguishes informative distribution shifts from waste in worker failures"},
    {"item": "P28", "why": "DriftMonitor detects silent model changes on held-out outside tasks"}
  ],
  "3": [
    {"item": "P20", "why": "OrganEcology measures worker contribution/correlation for worker-aware orchestration"},
    {"item": "P20e", "why": "EcologyReport guides spreading work across parallel lanes by measured contribution"},
    {"item": "P12", "why": "Contribution measurement for cascade/ensemble composition decisions"},
    {"item": "P24", "why": "EcologyMember and correlations form typed time-varying graph of system components"}
  ],
  "4": [
    {"item": "P20c", "why": "SpecialistEcology governs cascade routing (cheap->strong->Claude->owner) with quarantine"},
    {"item": "P31", "why": "ContributionExperiment and Specialist replacement for OpenRouter tier fallback logic"},
    {"item": "P13", "why": "Specialist governance for tool-making pipeline (spec card, checker, promotion)"},
    {"item": "P20e", "why": "Conflict-aware routing across equivalent pools with measured specialist outcomes"}
  ],
  "5": [
    {"item": "P14", "why": "InstrumentSpec and MeasurementReceipt for cross-architecture cost ranking (x86/arm64/Apple)"},
    {"item": "Q70", "why": "CalibrationCertificate and raw-byte receipts for native-time task measurement"},
    {"item": "Q71", "why": "InstrumentRegistry provides absolute time-per-instruction bands from reference workloads"},
    {"item": "Q72", "why": "MeasurementReceipt cross-checks cachegrind against perf hardware counters"},
    {"item": "Q75", "why": "Empirical verification of byte-for-byte weight reproduction on arm64"},
    {"item": "P15", "why": "StatefulAdapter and EnvironmentSpec for hardware layout/precision/memory as search dimensions"}
  ],
  "6": [
    {"item": "P18", "why": "StatefulAdapter and EnvironmentSpec for jail isolation proofs with external administration"},
    {"item": "Q62", "why": "EnvironmentTrace ensures valgrind runs without rlimits in confine mode"},
    {"item": "Q78", "why": "EnvironmentSpec for containers refusing /proc mounts or CI-only verifier path"},
    {"item": "Q79", "why": "EnvironmentTrace guarantees same cwd/HOME/visible files across counted/timed runs"},
    {"item": "P28", "why": "EnvironmentTask protocol for externally administered held-out agent tasks"}
  ],
  "7": [
    {"item": "P10", "why": "CoverageReport and Commitment compose honest system audit with missing-support tracking"},
    {"item": "P17", "why": "coverage() and allocate() build living capability map with evidence links per ability"},
    {"item": "P23", "why": "Commitment integrity and resolve_commitment for false-discovery control and forecasts"},
    {"item": "P26g", "why": "provenance.roots/independent via _cone and CoverageReport for independent source counting"},
    {"item": "Q36", "why": "CommitmentIntegrityError catches claims without committed evidence (ctest 0.862, etc.)"},
    {"item": "Q89", "why": "commit() and resolve_commitment put record results into ledger with integrity"}
  ],
  "8": [
    {"item": "P28", "why": "EvaluatorBoundary and ChallengeImport protocol for external validation on held-out tasks"},
    {"item": "P29", "why": "BuildCommitment and ChallengeImport for meta-harness judged only on held-out tasks"},
    {"item": "Q25", "why": "EvaluatorBoundary establishes held-out task set separate from model/harness/pool selection"},
    {"item": "P3", "why": "ChallengeImport for verifier-scored tasks in mixed first suite"},
    {"item": "P16", "why": "ChallengeImport protocol consumes published results as baselines with anti-contamination"}
  ],
  "9": [
    {"item": "P7b", "why": "HTTPJSONMeasurement executor for YouTube Data API comment retrieval"},
    {"item": "P7c", "why": "HTTPJSONMeasurement for headless-browser scrape executors with fixed contact quality"},
    {"item": "P16", "why": "FileHashPredicate and HTTPJSONMeasurement for consuming external outputs reproducibly"},
    {"item": "Q80", "why": "Auditable external-contact executor for record monitor from outside account"}
  ],
  "10": [
    {"item": "P26e", "why": "ExperimentPlanner and TestRanking directly ported for discriminating-test planner"},
    {"item": "P43", "why": "Hypothesis and CandidateTest select cheap tests between competing ops-fix hypotheses"},
    {"item": "P22", "why": "TestRanking orders experiments by information per unit cost vs unlock count"},
    {"item": "P5e", "why": "Discriminating test selection for successive halving over dev sub-folds"},
    {"item": "Q97", "why": "ExperimentPlanner chooses packaging_count experiment via fixed rule"}
  ],
  "11": [
    {"item": "P19", "why": "ViewContract and ExplanationArtifact for distillation: model->code with blinded verification"},
    {"item": "Q100", "why": "StudyPackage runs blinded studies to classify informative vs waste worker failures"},
    {"item": "P13", "why": "ExplanationStudyRegistry for tool-making pipeline explanation contracts"},
    {"item": "P32", "why": "Mutation and blinded-study packages scan model capabilities beyond chat"}
  ],
  "12": [
    {"item": "K208", "why": "DeterministicQuantityExtractor and ExtractionReceipt parse proposal outputs into store rows"},
    {"item": "K209", "why": "ExtractionBundle ingests proposals and clears skipped counts in build"},
    {"item": "K86", "why": "GenericClaimCarving for propose.yml arm input and packet-pilot JSON records"},
    {"item": "P5c", "why": "FacultyClaimExtractor evaluates cheapest accurate proposal (embeddings+linear)"},
    {"item": "P5d", "why": "ExtractionReceipt captures telemetry packet (stderr, instruction, cache context)"},
    {"item": "P7f", "why": "DeterministicQuantityExtractor drills full text into queryable store for models"},
    {"item": "P26a", "why": "ExtractionBundle and SourceRegion port per-source survival ledger for credibility"}
  ]
}
