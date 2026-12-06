# Major problem of week 2026-W49

**OpenAI batch API not supported by runnables**  (id: `openai-batch-api-not-supported-by-runnables`, signal: 54)

LangChain's batch methods across ChatModels and Runnables do not properly map to or support the native OpenAI batch API. This impacts developers looking to optimize high-volume, asynchronous agent workloads for cost and throughput.

## Why this one

High-volume, asynchronous agent workflows and batch processing are essential for production cost optimization, yet major frameworks like LangChain completely lack native mapping to OpenAI's Batch API within their Runnable abstractions. With a strong community signal and an existing partial prototype, this problem affects a massive developer base looking to scale agentic workloads economically. Building a dedicated, robust abstraction layer for batch-native agent runnables is highly feasible as a focused open-source project and fills a critical gap in agent ops infrastructure.

## Sources

- https://github.com/langchain-ai/langchain/issues/28508

Daily prototype: https://github.com/sathiya-22/openai-batch-api-not-supported-by-runnables-2026-12-04

---

## Problem
LangChain's batch methods across ChatModels and Runnables do not natively support or map to the OpenAI Batch API. Developers executing high-volume, asynchronous agent operations are forced to write bespoke polling and formatting logic, leading to massive cost penalties and architectural fragmentation.

## Evidence
- GitHub Issue: https://github.com/langchain-ai/langchain/issues/28508
- Community Signal: 54
- Status: Prototyped (https://github.com/sathiya-22/openai-batch-api-not-supported-by-runnables-2026-12-04)

## Proposed solution
Build an open-source companion library (`batch-runnables`) that wraps standard LLM runnable inputs into OpenAI Batch API JSONL formats, automatically handles file uploads, job creation, polling loops, result downloads, and parses outputs back into standard runnable execution structures.

## MVP scope
- JSONL file generation for standard chat runnable payloads.
- OpenAI Batch lifecycle management (create, check status, cancel).
- Automated polling mechanism with exponential backoff.
- Result mapping back to standard LangChain/Runnable result objects.

## Milestones
### Milestone 1: Core Formatter
- Implement serialization of runnable batch inputs into valid OpenAI `.jsonl` batch request payloads.

### Milestone 2: Lifecycle Manager
- Integrate OpenAI Files and Batches endpoints to upload, initiate, and monitor batch jobs asynchronously.

### Milestone 3: Result Deserializer & Runnable Integration
- Parse completed batch output files and map them back to expected runnable output schemas for seamless developer experience.
