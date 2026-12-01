# CPUInfer — MVP Design Context

**Status:** Proposed implementation design; no runtime is implemented by this document.
**Scope:** One dense GGUF model, one process, one CPU host, one interactive request at a time.
**Target:** AMD Zen 5 class CPU with runtime ISA detection; scalar fallback is required.
**Parent documents:** [Architecture](ARCHITECTURE.md), [Kernel design](KERNEL_DESIGN.md), and [Implementation roadmap](IMPLEMENTATION_ROADMAP.md).

> This is the module-wise context for the first CPU MVP. It makes the smallest correct path explicit: load a supported small dense model, prefill one prompt, decode tokens with a bounded KV cache, and emit reproducible measurements. Diagrams describe intended behavior, not implemented behavior.

## 1. MVP boundary

### In scope

- A selected dense Qwen-family fixture: initially Qwen3-0.6B **or** Qwen3.5-0.8B, after its exact GGUF layout is validated.
- GGUF metadata/tensor loading for the selected architecture and one verified dominant quantization format.
- Single-sequence prefill and batch-one autoregressive decode.
- Scalar reference operators plus runtime-selected native SIMD kernels.
- Contiguous preallocated KV cache, scratch arena, deterministic greedy sampling, and a command-line/benchmark harness.
- Exact logits/token comparison against a trusted runtime for fixed fixtures.

### Explicitly outside the MVP

- Generic graph compilation, arbitrary GGUF support, server scheduling, multi-request batching, MoE, speculative decoding, persistent prefix cache, and recurrent state.
- A mandatory AOCL or ZenDNN dependency. Those remain optional providers behind kernel dispatch.
- An unqualified throughput claim. Performance is reported only with the provenance defined in [Benchmark plan](BENCHMARK_PLAN.md).

## 2. System map and dependency rule

```mermaid
flowchart TB
    CLI[CLI / benchmark harness] --> CTRL[Generation controller]
    CLI --> OBS[Run manifest + diagnostics]
    CTRL --> TOK[Tokenizer + sampler]
    CTRL --> EXEC[Fixed transformer executor]
    LOAD[GGUF loader + model validator] --> STORE[Weight store + packer]
    LOAD --> TOK
    STORE --> EXEC
    EXEC --> DISP[Kernel dispatch]
    DISP --> NATIVE[Scalar / AVX2 / AVX-512 kernels]
    DISP -. optional .-> EXT[AOCL / ZenDNN providers]
    EXEC --> MEM[Activation arena + KV cache]
    EXEC --> POOL[Persistent worker pool]
    CTRL --> OBS
    EXEC --> OBS
    DISP --> OBS
```

**Dependency rule:** product/control modules depend on semantic contracts, never on SIMD intrinsics or third-party handles. A native provider receives validated views and returns a status; it cannot alter model semantics, own request lifecycle, or allocate inside decode without declaring it.

## 3. Module inventory

| ID | Module | Owns | MVP exit evidence |
|---|---|---|---|
| M01 | CLI and benchmark harness | commands, effective configuration, output, process exit | fixed prompt can run and emits a manifest |
| M02 | GGUF loader and model validator | file mapping, metadata, tensor descriptors, architecture checks | unsupported model/quantization is rejected before execution |
| M03 | Weight store and preparation | immutable tensor views, optional packed weights, preparation accounting | original and packed view agree on fixture blocks |
| M04 | Tokenizer and sampler | prompt tokenization, vocabulary mapping, deterministic next-token policy | reference token IDs and greedy choice match |
| M05 | Generation controller | one request lifecycle, prefill/decode split, cancellation boundary | exactly one terminal result and bounded output |
| M06 | Fixed transformer executor | validated layer sequence and operator orchestration | scalar logits match trusted fixture |
| M07 | Kernel dispatch and providers | capability matching, selected kernel reason, fallback | dispatch never chooses an unsupported kernel |
| M08 | Memory and KV cache | arenas, activations, layer KV layout, capacity | no steady-state decode allocations |
| M09 | Worker pool and observability | parallel regions, run identity, timing, counters | repeatable thread configuration and JSONL record |

## 4. End-to-end request flow

```mermaid
sequenceDiagram
    participant U as Operator
    participant C as CLI
    participant L as Loader
    participant G as Controller
    participant S as Tokenizer/Sampler
    participant E as Executor
    participant K as Dispatch/Kernels
    participant M as KV cache
    U->>C: run model.gguf prompt
    C->>L: inspect and validate model
    L-->>C: ModelHandle or diagnostic
    C->>G: GenerationRequest
    G->>S: tokenize prompt
    S-->>G: prompt token IDs
    G->>E: prefill(prompt token IDs)
    loop each prompt token
        E->>K: layer operations
        E->>M: append K/V at position
    end
    E-->>G: logits + prefill metrics
    loop until stop/max tokens
        G->>S: sample greedy token
        S-->>G: next token ID
        G->>E: decode(token, position)
        E->>K: decode kernels
        E->>M: append/read K/V
        E-->>G: logits + decode metrics
        G-->>C: token event
    end
    C-->>U: output + manifest location
```

```mermaid
flowchart TD
    A((Start)) --> B[Parse command and resolve config]
    B --> C{Config valid?}
    C -- No --> X[Report stable diagnostic]
    C -- Yes --> D[Load and validate GGUF]
    D --> E{Selected architecture and quantization supported?}
    E -- No --> X
    E -- Yes --> F[Prepare weights and allocate bounded state]
    F --> G[Tokenize prompt]
    G --> H[Prefill]
    H --> I{Prefill correct / request active?}
    I -- No --> Y[End request and write failure record]
    I -- Yes --> J[Sample next token]
    J --> K{Stop token or output limit?}
    K -- Yes --> Z[Write final metrics and exit]
    K -- No --> L[Decode one token]
    L --> J
```

## 5. Module designs

### M01 — CLI and benchmark harness

**Purpose.** Translate operator intent into a validated run. It composes modules in dependency order but does not perform tensor math.

**Inputs / outputs.** Input is an explicit model path, prompt or fixture, generation limits, thread count, and optional benchmark configuration. Output is streamed text, structured diagnostics, exit status, and a machine-readable run manifest.

**Rules.** Configuration precedence is defaults → config file → documented environment variables → CLI arguments. `inspect` validates metadata without initializing workers; `run` and `benchmark` create execution resources. A CPU feature report is descriptive, not permission to select unsupported kernels.

**Comic strip.**

```text
[Operator] -- "run --threads 8" --> [CLI receptionist]
                                       | validates the ticket
                                       v
                                  [Controller]
                                       |
                       tokens + manifest, never raw pointers
                                       v
                                  [Operator]
```

**Flowchart.**

```mermaid
flowchart LR
    A[argv] --> B[Parse]
    B --> C[Resolve config]
    C --> D{Valid?}
    D -- No --> E[Usage / diagnostic]
    D -- Yes --> F{inspect only?}
    F -- Yes --> G[Loader inspection]
    F -- No --> H[Compose controller]
    H --> I[Run or benchmark]
    G --> J[Render result]
    I --> J
```

**Verification.** Invalid configuration must fail before model mapping; JSONL manifests contain model hash, build, CPU feature set, thread policy, prompt/generation lengths, timings, and selected kernels.

### M02 — GGUF loader and model validator

**Purpose.** Establish the model trust boundary. It parses only the required GGUF structures and turns a file into immutable, checked metadata and tensor views.

**Owns.** File lifetime/mapping, header and metadata decoding, tensor directory, architecture identification, shape/stride/quantization validation, and descriptive rejection errors.

**Does not own.** Token generation, tensor computation, heap copies of all weights, or reinterpretation of unknown formats.

**Contract.** `load(path) -> Result<ModelSource, ModelError>`. A successful `ModelSource` guarantees each required tensor name is unique, byte ranges are inside the mapped file, dimensions fit checked arithmetic, and the selected model recipe recognizes every required tensor.

**Comic strip.**

```text
[GGUF crate] --> [Customs officer]
                   | checks passport: architecture, shapes, quant IDs
                   |-- mismatch --> [clear reason; no execution]
                   '-- accepted --> [read-only ModelSource]
```

**Activity diagram.**

```mermaid
flowchart TD
    A[Open model file] --> B[Read header and metadata]
    B --> C{GGUF structure valid?}
    C -- No --> X[Reject corrupt file]
    C -- Yes --> D[Build checked tensor directory]
    D --> E[Select exact model recipe]
    E --> F{Required names, shapes, dtypes present?}
    F -- No --> Y[Reject unsupported model]
    F -- Yes --> G[Create immutable tensor views]
```

**Verification.** Fixtures cover malformed offsets, duplicate/missing tensors, overflowed dimensions, unsupported quantization IDs, and a known supported model manifest.

### M03 — Weight store and preparation

**Purpose.** Provide immutable source weights and, only where measured, an aligned packed representation for a chosen kernel. Preparation is separate from generation so its time and peak memory are observable.

**State.** `SourceOnly`, `Preparing`, `Ready { source, packed_index }`, or `Failed`. The original view remains available until a packed representation has passed block-level validation and fallback is possible.

**Contract.** `weight_for(tensor, KernelRequirement) -> WeightView | Unsupported`. A `PackedWeightView` carries format, layout, dimensions, alignment, and source tensor identity; it is never a bare pointer.

**Diagram.**

```mermaid
flowchart LR
    S[Mapped GGUF tensor] --> V[Validate format and dimensions]
    V --> Q{Kernel needs packing?}
    Q -- No --> R[Source WeightView]
    Q -- Yes --> P[Allocate aligned packed buffer]
    P --> T[Transform exact blocks]
    T --> C{Compare to source reference}
    C -- Pass --> R2[PackedWeightView]
    C -- Fail --> F[Discard packed form; retain source]
```

**Verification.** Record preparation duration, packed bytes, peak load memory, and source/packed agreement. The decode loop cannot trigger a first-time repack.

### M04 — Tokenizer and sampler

**Purpose.** Keep text boundary work outside numerical kernels. It converts prompt text to IDs, converts selected IDs back to bytes/text, and owns an intentionally deterministic MVP sampler.

**MVP policy.** Parse tokenizer assets only for the selected model. Sampling defaults to greedy `argmax` with an explicit EOS/maximum-token stop. Temperature, top-p, penalties, and streaming UTF-8 edge behavior can be added only with fixed reference fixtures.

**Comic strip.**

```text
"Hello" --> [Tokenizer: text ⇄ token IDs] --> [Executor: logits]
                                             |
                                             v
                                      [Sampler picks ID 42]
                                             |
                                             v
                                    [Tokenizer renders text]
```

**Flowchart.**

```mermaid
flowchart LR
    A[Prompt bytes] --> B[Tokenize]
    B --> C[Validated token IDs]
    C --> D[Executor returns logits]
    D --> E[Mask invalid / apply stop policy]
    E --> F[Deterministic argmax]
    F --> G[Token ID and rendered bytes]
```

**Verification.** Known prompts must reproduce known token IDs. Tie-breaking, EOS, invalid vocabulary IDs, and max-token termination are test cases.

### M05 — Generation controller

**Purpose.** Own one generation lifecycle and maintain the boundary between user-visible events and numerical execution. It never selects a SIMD instruction or edits KV memory directly.

**Lifecycle.** `Created → Validated → Prepared → Prefilling → Decoding → Completed`; `Failed` and `Cancelled` are terminal. Exactly one terminal event is emitted. Cancellation is observed between whole-token operations in the MVP; native work already running is drained before its buffers are released.

**Diagram.**

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Validated: request/model accepted
    Validated --> Prepared: state allocated
    Prepared --> Prefilling
    Prefilling --> Decoding: first logits
    Decoding --> Decoding: emit token / next step
    Decoding --> Completed: EOS or limit
    Created --> Failed
    Validated --> Failed
    Prepared --> Failed
    Prefilling --> Failed
    Decoding --> Failed
    Prepared --> Cancelled
    Prefilling --> Cancelled
    Decoding --> Cancelled
    Completed --> [*]
    Failed --> [*]
    Cancelled --> [*]
```

**Verification.** Exercise empty prompt policy, invalid model handle, allocation failure, kernel error, cancellation during prefill/decode, and terminal-event uniqueness.

### M06 — Fixed transformer executor

**Purpose.** Execute the validated model recipe in a known layer order. This is deliberately a fixed dense transformer program, not a graph compiler.

**Per-token sequence.** Embed token → for each layer: RMSNorm → Q/K/V projections → RoPE → KV append → attention → output projection/residual → RMSNorm → gate/up projections → activation/product → down projection/residual → final norm → LM head. Exact names, ordering, epsilon, RoPE, head geometry, and activation are recipe data validated by M02.

**Inputs / outputs.** Input: token ID, position, `ModelSource`, `WeightStore`, `ExecutionState`. Output: final logits and per-stage timing. It may request views from M03 and operations from M07, but only M08 allocates the state it uses.

**Comic strip.**

```text
[Token] -> [Layer 0] -> [Layer 1] -> ... -> [Layer N] -> [Logits]
                 |              |                      |
              KV slot 0      KV slot 1              KV slot N

Each layer follows the same validated recipe; the executor conducts, kernels play.
```

**Activity diagram.**

```mermaid
flowchart TD
    A[Token ID + position] --> B[Embedding lookup]
    B --> C[For each validated layer]
    C --> D[RMSNorm]
    D --> E[Q, K, V projections]
    E --> F[RoPE on Q/K]
    F --> G[Append K/V]
    G --> H[Attention over 0..position]
    H --> I[Output projection + residual]
    I --> J[FFN norm, gate/up, activation, down]
    J --> K[Residual]
    K --> C
    C --> L[Final norm + LM head]
    L --> M[Logits]
```

**Verification.** First prove scalar operator tests, then layer snapshots, then final logits against a trusted runtime using identical model file, prompt template, token IDs, and position sequence. Compare logits before generated text.

### M07 — Kernel dispatch and providers

**Purpose.** Choose an implementation for an already-defined operation. The dispatcher does not decide model semantics and a provider cannot silently convert an unsupported quantization type.

**Key.** `{operation, m, n, k, batch, input/output types, quant format + block size, workload, ISA, alignment, stride}`. Selection is cached by stable shape/format key after first validation and includes a human-readable reason.

**Provider order.** Exact native scalar is the reference and universal fallback. AVX2/AVX-512 native paths are eligible only with runtime-visible requirements. Optional AOCL/ZenDNN providers are eligible only when the full descriptor, layout, lifecycle, and threading contract matches.

**Flowchart.**

```mermaid
flowchart TD
    A[Semantic operation + views] --> B[Build dispatch key]
    B --> C{Cached proven selection?}
    C -- Yes --> R[Run selected kernel]
    C -- No --> D[Check exact provider support]
    D --> E{Native SIMD eligible?}
    E -- Yes --> F[Select tested SIMD kernel]
    E -- No --> G{External provider exact match?}
    G -- Yes --> H[Select optional provider]
    G -- No --> I[Select scalar reference]
    F --> J[Cache selection + reason]
    H --> J
    I --> J
    J --> R
```

**Verification.** Test tails, block boundaries, strides, alignment, all selected ISA paths, fallback selection, and provider-unavailable behavior. Each optimized result is compared against scalar tolerance for the same inputs.

### M08 — Memory, activations, and KV cache

**Purpose.** Own bounded mutable state and memory lifetime. Immutable weights are never mixed into its arenas.

**Layout.** For the initial single sequence, reserve a contiguous capacity-fixed cache logically indexed as `[layer][kind(K/V)][token][kv_head][head_dim]`. Physical order may change only with a named layout version and updated attention kernel contract. Position is append-only during normal generation.

**Lifetime.** Model source/weights outlive request state. Request state owns activation ping-pong buffers, attention workspace, and KV cache. Scratch is reset at defined operation/layer boundaries; it cannot retain a view across reset.

**Diagram.**

```mermaid
flowchart TB
    MS[Model lifetime: mapped source + packed weights]
    RS[Request lifetime]
    MS --> W[Read-only weight views]
    RS --> A[Activation ping-pong arena]
    RS --> S[Bounded scratch arena]
    RS --> KV[KV cache: layer / K|V / token / head / feature]
    E[Executor] --> W
    E --> A
    E --> S
    E --> KV
```

**Flowchart.**

```mermaid
flowchart LR
    A[Request limits] --> B[Compute checked state bytes]
    B --> C{Within configured budget?}
    C -- No --> D[Reject before execution]
    C -- Yes --> E[Allocate arenas and KV once]
    E --> F[Prefill/decode uses views]
    F --> G[Reset scratch at defined boundary]
    G --> F
```

**Verification.** Check byte calculations for overflow, capacity exhaustion, per-layer offsets, KV read-after-append, and allocation counters proving no allocator calls in steady-state decode.

### M09 — Worker pool and observability

**Purpose.** Provide a bounded persistent parallel execution mechanism and evidence for every run. The pool is introduced only after M06 and M07 are correct single-threaded.

**Threading policy.** The controller owns one configured pool. A kernel/provider either uses that pool or owns its documented internal threads, never both for the same operation. Work is statically partitioned first; barriers exist only at real data dependencies. A one-thread configuration is always supported.

**Observability.** Emit structured events for model validation, preparation, selected kernel/backend + reason, prefill/decode latency, allocations, KV bytes, thread count/affinity, ISA feature set, and terminal status. Never record prompt text or model contents by default; include hashes and dimensions instead.

**Comic strip.**

```text
 [Executor] gives one bounded job     [Run recorder] writes the receipt
       |                                         ^
       v                                         |
 [worker 0] [worker 1] ... [worker N] ---- timings, selection, errors
       \____________ barrier only when needed ____________/
```

**Flowchart.**

```mermaid
flowchart TD
    A[Operation ready] --> B{Parallel threshold and policy met?}
    B -- No --> C[Execute caller thread]
    B -- Yes --> D[Partition work]
    D --> E[Submit to persistent workers]
    E --> F[Join required dependency]
    C --> G[Emit operation metrics]
    F --> G
    G --> H[Append JSONL manifest event]
```

**Verification.** Compare output across 1/2/4/8/16 threads where applicable, test worker startup/shutdown and error propagation, and verify a manifest contains the benchmark provenance required by the benchmark plan.

## 6. Execution modes are intentionally separate

| Concern | Prefill | Decode |
|---|---|---|
| Input rows | prompt-length chunk(s) | one token |
| Dominant projection shape | GEMM / multi-row GEMV | GEMV-like |
| Main optimization | reuse weights across rows | minimize weight bytes and coordination |
| Attention context | grows through prompt | reads full accumulated KV |
| Success metric | prompt tokens/s and TTFT | median/p95 inter-token latency and tokens/s |
| Dispatch expectation | may choose tiled/provider GEMM | normally favors native quantized GEMV |

The executor exposes the same semantic operators in both modes. M07 may select different implementations; M06 must not substitute a prefill-oriented kernel for decode solely because it wins a different shape.

## 7. Module interaction invariants

1. M02 validates model metadata before M03 packs weights or M08 allocates request state.
2. M06 reads model recipe metadata; it never infers shapes or quantization from raw tensor memory.
3. M07 receives complete descriptor/view contracts and returns explicit `Unsupported` or `KernelError`; it never performs lossy fallback conversion.
4. M08 performs all request-state allocation before the decode loop; M03 preparation is complete before first token.
5. M05 observes cancellation at deterministic safe points and disposes mutable state only after worker/provider completion.
6. M09 records selected provider and reason, so an end-to-end result can be tied to a concrete execution path.
7. Any optimized path must preserve the scalar-reference contract within documented tolerance before it becomes default dispatch.

## 8. Build order and gates

```mermaid
flowchart LR
    A[M01 harness + M02 loader] --> B[M04 tokenizer + M08 bounded state]
    B --> C[M06 scalar fixed executor]
    C --> D[Reference logits / tokens]
    D --> E[M07 dispatch + one quantized SIMD kernel]
    E --> F[M03 measured packing]
    F --> G[M09 worker pool + benchmark records]
    G --> H[Optional external providers]
```

| Gate | Required proof before moving on |
|---|---|
| G1: load | selected GGUF validates and unsupported inputs reject clearly |
| G2: scalar | fixed prompts reproduce trusted logits/tokens within documented tolerance |
| G3: optimized | SIMD kernel passes reference/tail tests and dispatch fallback tests |
| G4: steady state | decode allocation counter is zero after preparation |
| G5: measured | reproducible 1/2/4/8/16 thread data and complete JSONL manifests exist |

## 9. MVP acceptance checklist

- [ ] One named dense model artifact and quantization format load through M02.
- [ ] Scalar execution follows the validated recipe and matches reference fixture logits/tokens.
- [ ] Kernel selection is visible and always has a scalar fallback.
- [ ] Decode has no avoidable allocations or first-use packing.
- [ ] KV cache capacity is checked before execution and has explicit layout/version semantics.
- [ ] Prefill and decode are measured independently with complete provenance.
- [ ] Thread configuration is reproducible; external provider threading cannot oversubscribe M09.
- [ ] Optional AMD providers can be absent without preventing the baseline binary from running.

## 10. Deferred work (kept out of module contracts)

Add MoE/grouped GEMM, multi-sequence scheduling, prefix-state reuse, speculative decoding, recurrent/DeltaNet state, generalized graph planning, and broad GGUF compatibility only after the acceptance checklist is met. Each introduces new lifecycle or semantic contracts and should be designed as an additive module change rather than silently widening an MVP responsibility.
