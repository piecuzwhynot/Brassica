# Modular Specialist AI — Concept Summary

**Status:** concept / not implemented · open-source ecosystem idea · follows the Cauliflower roadmap
**Recorded:** 2026-11-25
**One line:** Do not compete on trillion-parameter generality; compete on single-subject excellence and free pluggability.

---

## 1. Core idea: bring the "discrete GPU / co-processor" model into LLMs

The mainstream route keeps building ever-larger "all-in-one" models that must hold all of human common sense,
chat, poetry, code and mathematics at once. That has two costs:

1. **Effective parameters are diluted.** In a trillion-parameter model, the capacity actually devoted to coding
   or mathematics may be a few hundred billion at most, while inference still carries a large amount of unused weight.
2. **Compute waste and black-box anxiety.** All-in-one inference is expensive, and the same model must both do hard
   work and speak plainly, often doing neither well (some models are competent at the task but explain it opaquely).

**Proposed split: separate responsibilities completely, and build an open-source Lego ecosystem.**
Nothing requires one model to be best at everything. Split into two kinds of highly specialised, freely composable models:

- **Interface / orchestrator front-end**: specialises in understanding vague human needs, translating complex output
  into plain language a child could follow, and calling external verification tools for quality control.
- **Single-subject specialist back-end**: may score zero on every other benchmark, but puts 100% of its parameter
  density into one field (pure coding, pure mathematics). It does not do small talk; it does the hard work to the limit.

---

## 2. System architecture and division of labour

    [ human user ]
          |  (natural language / vague request / audit the raw log)
          v
    +--------------------------------------------------------------+
    | Front-end: plain-language and orchestration brain            |
    |   1. understand the user's real intent                        |
    |   2. load a Skill / Plugin to adapt to a back-end (no retrain)|
    |   3. call external hard verification (compiler / tests / Lean)|
    |   4. translate the verified result into plain language,       |
    |      while keeping the raw output available for audit         |
    +--------------------------------------------------------------+
          |  ^  (minimal structured protocol / DSL, no filler)
          v  |
    +--------------------------------------------------------------+
    | Back-end: hot-swappable single-subject specialists            |
    |   - Coding specialist (code, code-drawn diagrams, spatial checks)
    |   - Math specialist (formal proofs, hard derivations)         |
    |   - extensible to other verifiable hard fields                |
    +--------------------------------------------------------------+

### 2.1 Front-end (communication + verification + translation)
- **Core ability:** strong intent understanding, fluent human expression, tool calling.
- **Hot-swap adaptation (Skill / Plugin):** switching to a new back-end (say from code to mathematics) does not
  require retraining the front-end. It already understands the user; it only needs the matching "communication
  manual" (Skill) to learn how to instruct the new back-end.
- **Objective acceptance and auditable trust:** the front-end does not need to out-depth the specialist. It
  objectively accepts results by calling third-party, community or in-house verification tools (run tests, read
  errors, check formal proofs). The back-end's raw output stays open to the user: the translation is convenient
  day to day, and the raw derivation can be opened at any critical point.

### 2.2 Back-end (pure single-subject specialist)
- **High parameter density:** even at 100B or less, because it does not learn small talk or unrelated common sense
  and puts all capacity into coding (and derived abilities such as code-drawn diagrams and spatial coordinate
  judgement) or mathematics, it can genuinely match or beat trillion-parameter general models on that single point.
- **High training freedom:** extreme reinforcement learning can be applied without worry, even if the back-end
  loses all conversational ability and speaks pure machine jargon, because the translator covers for it.

### 2.3 Middle communication layer (lessons from failure)
- **Do not use text binary such as `0111001`.** Hardware circuits understand 0 and 1, but neural networks think in
  continuous high-dimensional floating-point vectors. Forcing a model to emit binary characters is extremely
  token-expensive, and a single wrong bit collapses the semantics.
- **Correct direction:** a minimal structured machine protocol (DSL / compact instruction set) that strips human
  pleasantries and transmits only opcodes, parameters and status codes. It supports Skill hot-swapping, saves
  tokens and avoids distortion.

---

## 3. Open-source ecosystem and the compute argument

1. **Free plug-in both ways, no vendor lock-in.**
   - **Attach a specialist to others:** an open 100B pure-code model with a standard Skill can be called by
     Claude, DeepSeek or any other model that loads the Skill and pays a cheap API fee, instantly raising its
     coding ability to the top tier.
   - **Wrap others in a plain-language shell:** conversely, the communication front-end can sit outside other
     models. A model that works well but explains badly can have its opaque output translated into clear
     explanations by the front-end.
2. **Half the compute, far higher throughput per cluster.** No need to pile up trillions of parameters for
   generality; total parameters shrink and are called on demand. The same GPU cluster can serve an estimated
   50%+ more, which suits budget-constrained teams and local compute environments.
3. **Open source + transparency = trust moat.** Following the DeepSeek route, keep weights open and expose the
   reasoning process and raw output, using transparency and auditability to address the trust crisis around
   black-box AI.

---

## 4. Staged roadmap (continuing Cauliflower)

### Phase 1: build the plain-language front-end first (current priority)
- **Starting point:** the existing Cauliflower model (236M, currently able to hold a short conversation and
  unreliable beyond that), with a plan to scale toward 300M.
- **Goal:** do not chase deep knowledge or complex code yet. Focus on understanding real user needs, speaking
  clearly and naturally, honestly admitting ignorance, and basic structured instruction / tool calling.
- **Validation point:** at 300M–1B scale, test its usefulness as a front-end translator and requirement layer.

### Phase 2: minimal controlled experiment + first specialist back-end (code or math)
- **Controlled experiment:** at a smaller scale (1B–10B, once compute budget allows), run a fair comparison
  between "front-end + single-subject specialist" and "a single general model of equal total parameters",
  measuring single-subject ceiling, token cost and end-to-end task completion.
- **First domain:** coding or mathematics. Both have hard objective external verifiers: compilers, automated
  tests, Lean formal verification.

### Phase 3: Skill standardisation and two-way open integration
- Publish a standard Skill communication protocol and verifier integration spec.
- Open-source weights and integration templates so the community can attach specialists to third-party models,
  or wrap the plain-language front-end around other inference models.

---

## 5. Known risks, engineering pitfalls and open questions

Five real bottlenecks must be addressed directly in later design and experiments:

1. **It cannot rescue what was never said.** If an external model is merely opaque, the front-end can save it.
   But if the original model omitted a key error or skipped a step to save tokens, no translator can invent
   information that was never transmitted.
2. **Translator distortion.** In fuzzy decisions without a hard external verifier, the front-end may smooth over
   critical boundary conditions while popularising the result. Keeping the raw output available is the fallback.
3. **Cross-model messaging and context cost.** For a large codebase with hundreds of files, efficiently and
   cheaply passing project context to an external code specialist, without letting transfer and latency eat the
   compute savings, is the hardest engineering problem.
4. **The data wall for pure single-subject models.** High-quality pure-code or pure-math human data is finite;
   forcing a large model on it overfits. The breakthrough is probably not more human data but synthetic data plus
   reinforcement learning self-play against external verifiers (compiler / Lean).
5. **Hidden loss of cross-domain common sense.** Natural-language common sense, logic and coding ability often
   reinforce each other in the weights. Whether a specialist stripped of general knowledge develops understanding
   gaps on vague real business requests must be tested in the Phase 2 controlled experiment.
