# Topic 3.1 — Session-Aware KV Cache Orchestration for Agentic Inference

Agentic inference leaves long prefixes idle while tools run or users prepare the next turn. Keeping those prefixes in GPU memory can make continuations fast, but it also reduces capacity for active requests. We propose a session-aware policy that estimates when a prefix is likely to be reused and compares the value of retaining or restoring it with its memory and transfer costs. The predictor uses small survival tables conditioned on observable context, and the controller chooses among PIN, DEMOTE, and PREFETCH within the competition’s resource limits.

## Problem and scope

The implementation will target HiCache Linker Mode and its direct L1–L3 path. PIN retains a prefix in GPU memory, DEMOTE releases its GPU pages after a successful L3 backup, and PREFETCH restores it before a continuation arrives. Our working hypothesis is that distinguishing different kinds of idle intervals, then accounting for restore cost and cache pressure, can improve continuation-turn time-to-first-token (TTFT) while keeping throughput and L3 traffic under control.

The primary experiment will reproduce the official baseline with Linker Mode enabled and session orchestration disabled, using the same closed-loop AgentX Weka replay, model, load, and cache quota. Predictor inputs will be restricted to information available to the server at the decision time. Recorded future arrival times, final subagent durations, and eventual session outcomes remain hidden from the policy.

## Predicting the next turn

At the end of a turn, the predictor assigns the new idle interval to a small context bucket. We will start with Subagent-Wait, Short-Turn/Fast-Tool, Long-Turn, and Cold-Default. An explicit blocking child dependency can identify Subagent-Wait. Exposed tool classes, completed-turn lengths, and previously observed gaps can distinguish the other contexts. When a signal is unavailable, the routing rule falls back to the features the runtime actually provides. The rule is selected on development data and fixed before evaluation. Each interval keeps its entry context so that training and prediction use the same definition.

Each context maintains a survival table over a few dozen logarithmic time bins, initially covering roughly 100 ms to five minutes with additional tail handling. Session-local tables capture individual rhythms, and global tables pool evidence across sessions. Updates use decayed return-event counts and risk exposure, with unfinished waits contributing exposure only up to the current observation time. Observation cutoffs are treated as right censoring. A single interval is updated incrementally, avoiding repeated counting as it ages. We will bound per-session state and expire inactive records.

Sparse session histories are smoothed toward the global curve for their context. With n denoting the decayed historical weight and κ the prior strength, the estimate is

$$
\widehat{S}_{s,c}(t)=\frac{n_{s,c}S^{\mathrm{local}}_{s,c}(t)+\kappa S^{\mathrm{global}}_c(t)}{n_{s,c}+\kappa}
$$

A context with insufficient support falls back to the overall global curve. For an interval that has already lasted a seconds, the probability of a return during the next Δ seconds remains

$$
P(T\leq a+\Delta\mid T>a,s,c)=1-\frac{\widehat{S}_{s,c}(a+\Delta)}{\widehat{S}_{s,c}(a)}
$$

Queries use monotone survival estimates and a minimum-support check in the tail. This keeps the prediction path to small arrays and scalar arithmetic. We will measure its CPU time, memory use, and probability calibration. A known blocking dependency can also defer speculative L1 reservation. An observed child completion triggers a fresh cache decision, while the survival estimate continues to use the interval’s entry context. This rule applies only when the dependency is explicitly known to block the parent.

## Turning a prediction into a cache decision

Return probability alone does not determine the action. We will measure prefill and L3 restore latency as functions of prefix size, queue depth, and concurrency, then evaluate candidate actions over a bounded horizon. Their scores combine expected TTFT saved with penalties for marginal GPU byte-seconds, total L3 bytes, and transfer queueing. The calculation uses backend-valid, page-aligned prefix boundaries. Shared pages are charged once, including any ancestor pages protected by a radix-tree pin.

A high-value resident prefix receives a reference-counted pin lease when it fits the session and global budgets. As its value falls or active requests need the reserved capacity, the lease is released and the prefix becomes a demotion candidate. Separate admission and release thresholds, together with a minimum dwell time, limit oscillation. The active-request reserve remains a hard constraint. A demotion keeps the source pages protected until the backup acknowledgement succeeds, and a failed write leaves the source resident.

For an L3-resident prefix, the controller compares candidate prefetch times using the conditional return distribution and measured restore latency. It admits a read only when the expected benefit covers the transfer and occupancy costs. We will evaluate bounded prefetch windows at valid restore boundaries, limiting both allocated GPU pages and in-flight bytes. The usefulness of overlapping transfers with computation will be measured on the pinned backend. Transfer concurrency and decode-latency feedback will constrain speculative work when it interferes with active requests.

The executor deduplicates overlapping requests and lets a normal continuation join compatible in-flight work. Every operation carries an ID and generation. A reset, cancellation, or newer transition invalidates obsolete completions, while source and destination protection remain in place until the backend confirms that access has ended. Logical owners hold separate leases on a shared prefix, and the physical pin is released after the final owner lets go.

## SGLang integration

We propose to separate the policy from the engine operations it invokes. The routing/orchestration layer supplies session and branch lifecycle events, and the worker performs local capacity admission and cache execution. A single-worker deployment can run the same policy locally. The interface should also accept orchestrator-issued actions when sessions span serving instances. The existing [session-aware routing policy](https://github.com/sgl-project/sglang/blob/main/sgl-router/src/policies_reorg/session_aware.rs) provides the placement integration point, with the exact lifecycle interface to be agreed against the target development branch.

Runtime configuration will be pinned through [memory.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/fields/memory.py). In [unified_cache_linker.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py), we plan to reuse lookup, offload, and load completion paths and add a node-anchored entry point for idle-session prefetch. Pinning and demotion will use the operations exposed by [unified_tree_core_interface.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_cache/unified_tree_core_interface.py). The implementation must account for the full protected root path and keep ownership bookkeeping consistent with physical allocation.

Tensor-parallel participants will agree on the operation generation and restorable page range before publication. Error and cancellation paths must preserve the required collective participation, and a restored prefix becomes usable only after the required device writes finish. Tests will cover partial submission, timeout, reset, late completion, shared-prefix ownership, and worker restart. We will extend [metrics_collector.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/observability/metrics_collector.py) with decision counts, physical bytes, queue time, stale completions, and wasted prefetch traffic.

The integration will be checked against the discussions on [session and branch identity](https://github.com/sgl-project/sglang/pull/54181), [storage hints](https://github.com/sgl-project/sglang/pull/54180), [prefetch windows](https://github.com/sgl-project/sglang/pull/58682), [capacity admission](https://github.com/sgl-project/sglang/pull/61541), [lookahead](https://github.com/sgl-project/sglang/pull/61542), and [retry behavior](https://github.com/sgl-project/sglang/pull/61543). These are design references whose applicable interfaces will be confirmed on the selected branch.

## Implementation and evaluation

We will first reproduce the official closed-loop baseline and record its continuation TTFT, critical-path L3 reads, and throughput. Replay must preserve session and branch dependencies while allowing measured serving completion times to affect subsequent dispatch. We will then use SGLang HiSim where suitable, extending only the state and event modeling needed to compare this policy. Prefill and restore measurements from the target setup will calibrate the simulator before it is used to screen context rules, smoothing strength, thresholds, and prefetch windows.

The runtime policy will remain behind a feature flag for direct comparison with the baseline. End-to-end runs will compare it with LRU, SLRU, and fixed idle-time TTL, followed by ablations of context conditioning, session-level smoothing, and proactive prefetch. Additional checks will isolate shared-prefix accounting and hysteresis. Development and held-out splits will keep related branches together. Hyperparameters will be frozen before held-out evaluation, with causal online updates permitted only after their observations become available.

The report will retain the competition’s three primary metrics and include TTFT tails, GPU occupancy, total L3 reads and writes, queue time, wasted prefetch bytes, and controller overhead. Reporting total traffic alongside critical-path reads will expose the cost of moving I/O earlier. Repeated runs and session-level confidence intervals will quantify variability where the sample size permits. We will define success from the official scoring procedure and throughput constraints, with correctness tests passing and enough configuration detail to reproduce the result.

## Team background

Pengfei He — B.Eng. and M.Eng. student at UESTC;  [GitHub homepage](https://github.com/HGinkgo).

Yeerzhati Abudunuer — B.Eng. from ZJU, Ph.D. student at CUHK; [Google Scholar](https://scholar.google.com/citations?user=64EqKCMAAAAJ&hl=zh-CN&oi=ao).

Jinqi Jiang — Bachelor of Engineering from HUST; [Google Scholar](https://scholar.google.com/citations?hl=zh-CN&user=1og26M0AAAAJ).

## Related research

Relevant work on multi-tier KV-cache orchestration and prefetching includes [MORI](https://arxiv.org/abs/2606.00866), [PBKV](https://arxiv.org/abs/2605.06472), and [KVFlow](https://arxiv.org/abs/2507.07400). We will compare their workload assumptions, transfer paths, and orchestration interfaces with the competition setup when positioning the final design.

## Questions to align with the maintainers

Before implementation, we would like to confirm the baseline commit and model configuration, the intended development branch, and the official metric implementation. We also need to establish which session, branch, tool-call, and blocking-dependency events are exposed to the policy, together with the orchestrator action interface and the L3 backend’s restore boundaries, cancellation guarantees, and failure semantics. These details will determine the final context buckets, execution hooks, and cost calibration.

## References

Topic 3.1: [ModelScope topic page](https://modelscope.cn/active/AIHT2027?topic=3.1)

AgentX Weka trace: [Hugging Face dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)

SGLang HiCache overview: [HiCache](https://www.sglang.io/blog/hicache)

SGLang unified-cache external linker: [unified_cache_linker.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py)

SGLang cache design RFC: [RFC #27574](https://github.com/sgl-project/sglang/issues/27574)
