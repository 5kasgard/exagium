# Foundational Scientific Intelligence and Autonomous Discovery

**Status:** proposed research programme  
**Type:** long-horizon mission / programme, decomposable into bounded investigations and jobs  
**Initial application:** fusion science as a demanding validation domain; not the programme's boundary  
**Relationship to Exagium:** an application of Exagium's broader discovery, construction, composition, measurement, evidence and meta-optimisation ambitions  
**Implementation status:** vision and research plan only; this document does not claim that the required capabilities exist or authorise autonomous training, spending, deployment or self-modification.

## 1. Mission

Develop the ability to construct scientific systems that can acquire, derive, represent, test, connect and extend foundational mathematical and scientific knowledge, then apply that knowledge to solve increasingly difficult problems and develop better methods for solving them.

The target is not simply a language model that knows scientific literature, nor a simulator trained to imitate one physical domain. It is an evolving collection of verified and composable scientific capabilities: mathematical reasoning, equation manipulation, numerical computation, physical modelling, hypothesis generation, experimental design, uncertainty analysis and independent validation.

Exagium's role is to discover, build, compose, evaluate and improve these capabilities. The scientific systems it constructs are products of the programme, not a new monolithic identity for Exagium.

## 2. Why this should be a programme, not one job or feature

The objective spans multiple disciplines, computational methods, evidence sources and levels of maturity. It cannot be completed by one bounded job, one model-training run, one dataset or one specialised agent.

Use the following hierarchy:

- **Mission:** establish increasingly capable, reliable scientific problem-solving and discovery.
- **Programme:** coordinate the research streams, shared foundations, resources, evidence and milestones needed to pursue that mission.
- **Investigation:** answer a bounded research question or test a specific hypothesis.
- **Job:** perform an executable unit of work with explicit inputs, outputs, dependencies, budget and acceptance criteria.
- **Capability:** a reusable, versioned ability demonstrated by evidence (for example, symbolic derivation, a validated solver, a learned operator or an uncertainty estimator).
- **Composition:** a system assembled from capabilities, with its own interface, dependencies, costs, limitations and evidence.

A programme may generate many investigations and jobs. A completed job is not programme progress unless its result resolves a question, improves a capability, reduces uncertainty or enables a validated next step.

## 3. Foundational premise

Prioritise learning the reusable mathematical and physical structures from which domain behaviour follows, rather than beginning by fitting a model to one application domain.

This does **not** mean that exposure to fundamentals automatically creates understanding. A language model may reproduce derivations without executing them reliably; a neural model may fit simulated trajectories without learning a transferable physical law. Claims of understanding must be operationalised as capabilities and tested on problems that were not used to train, tune or select the system.

The programme should distinguish at least four kinds of competence:

1. **Knowledge retrieval and explanation:** find, attribute and explain established results, assumptions and limitations.
2. **Formal and symbolic reasoning:** derive, transform and check mathematical expressions and arguments.
3. **Computational problem-solving:** construct and use numerical, symbolic and simulation methods.
4. **Empirical scientific discovery:** propose hypotheses, design informative experiments, compare predictions with observations and revise models.

Progress in one category must not be represented as proof of progress in the others.

## 4. Foundational curriculum and capability map

Build the curriculum as a dependency-aware map, not a rigid universal sequence. Identify prerequisites, alternative formulations, validity domains and cross-domain relationships.

### 4.1 Mathematics

Initial areas to investigate:

- Linear algebra, matrix analysis and tensor calculus.
- Single- and multivariable calculus; vector calculus.
- Ordinary and partial differential equations.
- Dynamical systems, nonlinear dynamics, stability and bifurcation theory.
- Real and complex analysis.
- Probability, statistics, stochastic processes and Bayesian inference.
- Numerical analysis, approximation, discretisation and error analysis.
- Optimisation, variational methods and constrained optimisation.
- Geometry, differential geometry, topology and symmetry.
- Information theory, graph theory and relevant algebraic structures.

### 4.2 Physical sciences

- Classical mechanics and analytical mechanics.
- Electromagnetism and Maxwell's equations.
- Thermodynamics and statistical mechanics.
- Quantum mechanics and atomic / nuclear foundations.
- Fluid mechanics and continuum mechanics.
- Kinetic theory, transport phenomena and wave physics.
- Materials science, solid-state physics and radiation-matter interaction.

### 4.3 Computational and experimental foundations

- Scientific programming and reproducible computation.
- Symbolic algebra and theorem proving.
- Numerical solvers for ODEs, PDEs and coupled systems.
- High-performance and heterogeneous computing.
- System identification and parameter estimation.
- Experimental design, metrology and calibration.
- Uncertainty quantification, sensitivity analysis and error propagation.
- Data provenance, scientific workflow reproducibility and independent replication.

This list is a starting map, not a claim that every topic is equally necessary or should be trained into one model.

## 5. Learn structures and operations, not just text

The programme should investigate multiple representations and learning mechanisms. No single architecture is assumed to be sufficient.

Candidate approaches include:

- Language models for literature navigation, explanation, synthesis and hypothesis articulation.
- Symbolic systems for algebra, calculus, equation transformation and exact manipulation.
- Theorem provers and formal methods for selected claims, invariants and derivations.
- Numerical solvers for solutions where analytic methods are unavailable or impractical.
- Physics-informed and constraint-aware learning where governing equations and boundary conditions are known.
- Neural operators and related architectures for learning mappings between functions or physical fields.
- System-identification and equation-discovery methods for inferring dynamics from observations.
- Probabilistic models for uncertainty, latent variables and competing hypotheses.
- Evolutionary, gradient-based and Bayesian optimisation for different search geometries and evaluation costs.
- Graph-based or structured representations for dependencies, entities, equations, mechanisms and compositions.

The system should select methods based on the problem's mathematical structure, evidence requirements and full cost. Gradient descent is one optimisation method, not a universal solution to nonlinear scientific problems. A learned approximation is not a replacement for a trusted solver unless it demonstrates the required accuracy, stability and validity over a declared operating domain.

## 6. A reusable representation of scientific problems

Investigate a common representation that can express, without flattening their differences:

- State variables and state spaces.
- Parameters, fields, tensors and distributions.
- Governing equations and transformation rules.
- Initial and boundary conditions.
- Constraints, symmetries and conserved quantities.
- Interactions, couplings and dependencies.
- Observables, measurements and latent quantities.
- Approximation assumptions and validity domains.
- Numerical methods and solver requirements.
- Uncertainty, sensitivity and competing explanations.
- Predictions, experiments and falsification criteria.

The representation should support multiple levels of description. For example, a plasma can be modelled using fluid approximations in one regime and kinetic descriptions where particle distributions matter. The system must record which approximation is being used, why it is appropriate and where it may fail.

A shared representation is a research target, not permission to force every scientific domain into one universal schema prematurely.

## 7. Cross-domain transfer as a central test

A major hypothesis is that mathematical and computational capabilities learned in one domain can transfer to another when the underlying structures and constraints genuinely correspond.

Examples worth testing include:

- Stability analysis across mechanical, electrical and plasma systems.
- Conservation-law reasoning across mechanics, thermodynamics and electromagnetism.
- Numerical methods across fluid dynamics, heat transfer and plasma transport.
- Geometric methods across electromagnetic field configurations and other constrained dynamical systems.
- System identification across physical experiments with different observables.

Do not infer transfer from similar terminology or superficial equation shape. Define the structural correspondence, identify assumptions that differ, and test on held-out domains and regimes. Record negative transfer and cases where a method fails.

The goal is not a single universal model that performs every task. It may be a portfolio of specialised capabilities with explicit interfaces and a system that can select and compose them.

## 8. Fusion as an initial proving ground

Fusion is a valuable application because it couples difficult mathematical and physical problems across multiple scales. It should be an early demanding test, not the sole objective or the organising principle of the curriculum.

Potential application streams include:

1. Plasma dynamics: fluid, kinetic and electromagnetic descriptions; turbulence, transport, stability and disruptions.
2. Magnetic configuration and control: field geometry, equilibrium, control and optimisation.
3. Heat and particle exhaust: boundary physics, transport and plasma-facing components.
4. Materials: neutron damage, thermal stress, degradation and lifetime prediction.
5. Fuel cycle and blanket systems: tritium breeding, extraction, inventory and coupled neutronics / thermal processes.
6. Integrated plant models: connect plasma, materials, heat removal, fuel, maintenance, availability and energy conversion.

A first scientific demonstrator should be narrow enough to validate rigorously. One candidate is cross-regime prediction and stability analysis for a well-defined nonlinear dynamical system, followed by a plasma-specific benchmark using independently generated simulation cases. The exact first problem must be selected after reviewing available trusted solvers, datasets, compute and evaluation methods.

Do not claim that a model has discovered better confinement or improved fusion performance based solely on synthetic data or its own evaluator.

## 9. Evidence and evaluation requirements

Every capability and composition must carry an evidence record. At minimum, record:

- Exact task and scientific question.
- Source data, provenance, licences and preprocessing.
- Governing equations, assumptions and boundary conditions.
- Model, solver, code and dependency versions.
- Training, tuning, validation and held-out splits.
- Baselines and why they are appropriate.
- Metrics, tolerances and acceptance rules fixed before final evaluation.
- Numerical error, stability, conservation residuals and uncertainty where relevant.
- Performance across operating regimes, including failure boundaries.
- Independent checks and reproduction instructions.
- Full costs: data acquisition, training, search, execution, measurement, verification, maintenance and compute / energy.
- Known limitations, negative results and revalidation triggers.

Use independent evaluators wherever possible. A candidate must not choose its own benchmark, tune against the final test set, certify its own result and then promote itself. Separate proposal, execution, measurement, verification, selection and approval authority according to risk.

A result should be labelled according to what was actually established: reproduced, numerically validated, experimentally corroborated, independently replicated or still hypothetical. These labels are not interchangeable.

## 10. Programme workstreams

The programme can be decomposed into parallel but dependency-aware streams:

### A. Scientific knowledge and provenance

Acquire and index authoritative textbooks, papers, datasets, equations, experimental records and software. Preserve source attribution, version, licence, context and uncertainty. Distinguish published claims from independently reproduced results.

### B. Mathematical reasoning and verification

Build tests for derivation, symbolic manipulation, numerical reasoning, proof assistance and detection of invalid assumptions. Use formal verification selectively where claims can be formalised; do not make one proof assistant or formal language the programme's organising principle.

### C. Computational methods and solvers

Discover, integrate and validate symbolic engines, numerical libraries, PDE / ODE solvers, simulation codes and heterogeneous compute. Treat solver outputs as evidence-bearing results with numerical limitations, not unquestionable ground truth.

### D. Scientific learning systems

Evaluate language models, neural operators, physics-informed learning, system identification, equation discovery and hybrid approaches against appropriate baselines. Prefer small, testable capability increments over an early attempt to train one enormous model.

### E. Experimental design and measurement

Develop methods to select experiments that distinguish hypotheses and reduce uncertainty. Optimise information gained per full unit of cost, not simply the number of simulations or experiments run.

### F. Composition and cross-domain transfer

Compose mathematical, symbolic, numerical, learned and experimental capabilities. Test whether transfer is real, useful and robust. Preserve component-level evidence and evaluate the composition independently.

### G. Scientific applications

Use fusion and later other domains as application programmes. Application streams should expose missing foundational capabilities and return validated generalisable methods to the shared capability pool.

### H. Governance and scientific integrity

Maintain provenance, evidence maturity, independent evaluation, budget limits, permission boundaries, reproducibility, rollback and revalidation. The authority to propose or train a candidate must not imply authority to certify or deploy it.

## 11. Staged programme progression

Stages are gates based on evidence, not calendar promises.

**Stage 0 — Readiness and architecture mapping**

- Map existing Exagium capabilities to the workstreams above.
- Identify actual data, compute, solvers, provider integrations, queue/job contracts and evidence mechanisms.
- Identify missing interfaces and dependencies.
- Verify that an investigation can move from proposal through executable work, persisted results, independent evaluation and retained capability.
- Do not start expensive training or build a parallel orchestration stack before this review.

**Stage 1 — Foundational competence benchmarks**

- Assemble a small, licensed and provenance-tracked benchmark spanning mathematical derivation, numerical problems, physical reasoning and uncertainty.
- Include exact-answer, executable and independently checkable tasks.
- Establish baselines across models and symbolic / numerical tools.
- Test held-out problem families, not just variations of memorised exercises.

**Stage 2 — Hybrid scientific capability prototypes**

- Compose language, symbolic, numerical and verification tools.
- Test whether the system selects methods appropriately and detects when it cannot solve a problem.
- Evaluate correctness, robustness, uncertainty calibration and full cost.

**Stage 3 — Cross-domain transfer**

- Train or adapt selected capabilities on foundational structures.
- Test transfer to genuinely held-out scientific domains and operating regimes.
- Compare with domain-specific systems and conventional computational methods.
- Preserve failures and negative transfer.

**Stage 4 — Fusion demonstrator**

- Select a narrow plasma or fusion problem with trusted reference solvers or experimental evidence.
- Build a reproducible benchmark and independent evaluation path.
- Demonstrate measurable improvement in prediction, speed, experiment selection or understanding without weakening physical validity.

**Stage 5 — Autonomous research loops**

- Allow the system to propose research questions, construct candidate methods, allocate bounded experiments, evaluate evidence and retain validated capabilities.
- Keep high-impact scientific claims, physical experiments, paid resources and deployment behind explicit approval boundaries.
- Measure whether autonomy improves useful discoveries per full cost rather than merely generating more work.

**Stage 6 — Controlled improvement of scientific intelligence**

- Let Exagium investigate improvements to the models, methods, evaluation processes and compositions that produce scientific capabilities.
- Require independent tests, dependency analysis, rollback and revalidation.
- Protect the invariants and governance mechanisms from being silently rewritten by the process they govern.

## 12. Initial bounded investigations

The programme should begin by generating and prioritising small investigations, not by creating one enormous unbounded job. Candidate first investigations:

1. **Capability inventory:** which existing Exagium components already support scientific research, computation, evidence and evaluation, and what is actually wired end-to-end?
2. **Benchmark design:** what is the smallest credible benchmark for mathematical and scientific reasoning that includes independently checkable outputs and held-out structures?
3. **Toolchain survey:** which symbolic, theorem-proving, numerical and scientific-computing tools can be integrated, under what licences and resource constraints?
4. **Scientific representation prototype:** can a narrow schema represent equations, assumptions, variables, constraints, solver choices and evidence without losing essential domain semantics?
5. **Transfer experiment:** can a validated mathematical capability transfer between two structurally related but distinct dynamical-system tasks?
6. **Fusion problem selection:** which narrowly scoped plasma problem has accessible, trustworthy simulation or experimental reference data and a meaningful baseline?

Each investigation must have an explicit question, scope, dependencies, cost ceiling, deliverable, acceptance criteria and stop condition. The first implementation work should follow the Stage 0 readiness assessment.

## 13. Relationship to Exagium's architecture

This programme should use and strengthen Exagium's existing architectural direction rather than introduce a parallel scientific-agent silo.

- **Discovery** finds literature, methods, hypotheses, resources and missing capabilities.
- **Experimentation and measurement** executes solvers, simulations, benchmarks and experiments, then measures uncertainty and cost.
- **Composition and construction** builds hybrid scientific systems from reusable capabilities.
- **Knowledge and evidence** preserves equations, assumptions, data provenance, results, failures, dependencies and evidence maturity.
- **Meta-optimisation** improves how scientific capabilities and the research process itself are discovered, constructed, measured and selected.

It depends on the shared capability model, explicit investigation lifecycle, heterogeneous computational substrate, full-cost measurement and governed recursive improvement described in the wider Exagium architectural vision. It should not create its own competing queue, ledger, capability registry or authority model.

## 14. Risks and non-goals

Explicitly avoid:

- Treating a literature-trained language model as a scientific reasoner without task-level evidence.
- Treating simulation imitation as discovery of governing laws.
- Assuming gradient descent is suitable for every search or physical problem.
- Assuming one universal model or representation will outperform specialised compositions.
- Training on unlicensed or poorly attributed material.
- Leaking held-out data into training, tuning or model selection.
- Allowing a candidate or its author to certify its own correctness.
- Confusing numerical convergence with physical validity.
- Claiming cross-domain transfer without held-out evaluation.
- Launching expensive training, paid inference or physical experiments without budgets and approval.
- Allowing autonomous research to modify its own evidence standards, safety boundaries or approval rules.
- Measuring progress by papers indexed, tokens generated, jobs completed or models trained rather than validated scientific capability and useful uncertainty reduction.

## 15. Programme-level success criteria

The programme is succeeding when Exagium can demonstrate, with reproducible evidence, that it can:

1. Identify a scientific problem and its prerequisites, assumptions and unresolved uncertainties.
2. Select or construct appropriate mathematical and computational methods.
3. Produce derivations, calculations, simulations or predictions that pass independent checks.
4. Recognise approximation boundaries and report when evidence is insufficient.
5. Transfer selected capabilities to held-out domains where structural correspondence justifies the attempt.
6. Compose specialised capabilities into a system that outperforms relevant alternatives after full costs are counted.
7. Design informative next experiments and improve the rate of validated discovery.
8. Retain discoveries, negative results, provenance and dependencies in reusable form.
9. Improve the scientific process itself without weakening evidence integrity or governance.

The central measure is not whether Exagium produces more scientific output. It is whether it produces more **validated, reusable scientific capability and uncertainty reduction per full unit of cost**, while remaining able to explain what it knows, what it assumes and what it cannot establish.

## 16. Guiding statement

Build the foundations from which scientific capabilities can be derived, tested, composed and improved. Use difficult real-world domains such as fusion to expose where those foundations fail. Let evidence determine which methods survive, which transfer, and which should be discarded.

Exagium should not be designed around today's model, solver, scientific domain or preferred mathematical technique. It should become increasingly capable of discovering which combination of knowledge, mathematics, computation, experimentation and verification is appropriate for the problem at hand — and of establishing whether the result is actually better.
