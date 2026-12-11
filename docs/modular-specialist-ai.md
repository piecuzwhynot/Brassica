# Modular Specialist AI — architecture note

**Status:** direction / roadmap. Nothing in this note is claimed as implemented.

## Problem

A single 236M model cannot be good at conversation *and* facts *and* code *and* math.
Scaling it until it can is expensive and, at this budget, impossible.
The current model is deliberately narrow: it chats, it is honest about what it does not know.

## Proposal

Three layers, each replaceable without retraining the others:

1. **Conversational front-end** (Cauliflower / Broccoli)
   Owns tone, empathy, clarification, and the decision of *when* to hand off.
   This is the part that must feel human; it is also the cheapest to train.

2. **Specialist backends** (hot-swappable, one subject each)
   Facts/search, code execution, math, vision, each behind the same request schema.
   A specialist can be a small fine-tune, a retrieval index, a calculator, or an external API.
   Adding one does not touch the front-end weights.

3. **External verifiers**
   Code is checked by running tests. Math is checked by a calculator. Facts carry citations.
   Output is only shown as "verified" when a verifier passes it; otherwise it is labelled as a guess.

## Interfaces

    route.request  = {utterance, history_digest, confidence}
    route.response = {specialist: "code" | "math" | "search" | null,
                      args: {...}, fallback: "chat"}

The router starts as rules (keywords + heuristics) and is replaced by a small classifier once
enough routing logs exist. Routing mistakes degrade to normal chat, never to a crash.

## Why this shape

- A small model's strength is *tone*, not *knowledge*; pushing knowledge into weights wastes capacity.
- Verifiers turn "plausible text" into "checked result", which is the actual product requirement.
- Specialists can be added, swapped, or removed independently; the front-end stays stable.

## Roadmap

| Step | Deliverable | Status |
|---|---|---|
| 1 | Chat front-end (V3) | done |
| 2 | Rule-based router v0 | planned |
| 3 | First specialist (search or calculator) | planned |
| 4 | Verifier contract + "verified" label | planned |
| 5 | Routing logs -> small classifier | planned |

## Metrics

- Routing accuracy on a hand-labelled set of 300 utterances
- Specialist answer correctness (with and without verifier)
- Fallback rate and latency added by routing

## Risks

- Router errors are user-visible; fallback to chat must always be safe.
- Specialists add operational surface (APIs, keys, rate limits).
- "Verified" must never be claimed without an actual verifier pass.
