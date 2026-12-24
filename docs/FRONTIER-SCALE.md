[← Back](../README.md)

# Frontier-scale migration guide

This repository deliberately separates a working C# transformer trainer from claims about frontier-scale performance. The model definition and data pipeline can describe large dense models, but the included shared-filesystem gradient reducer is a correctness transport, not a high-performance cluster backend.

## macOS development path

On an Apple Silicon Mac, the default `TorchBackend=cpu` package supplies the native macOS libraries. The program chooses Apple MPS when TorchSharp reports that it is available and otherwise uses the CPU. macOS does not use CUDA. Use the Mac only for small development and correctness tests; move large training runs to Linux GPU nodes with a production distributed backend.

## Current execution path

Each process:

1. Reads `WORLD_SIZE`, `RANK`, and `LOCAL_RANK`.
2. Creates an identical model replica from the same initialization seed.
3. Uses a rank-specific data and stochastic-layer random stream.
4. Accumulates gradients locally.
5. Averages gradients through `IGradientReducer`.
6. Applies the same AdamW update on each rank.
7. Lets rank zero write checkpoints.
8. Writes a fingerprint of its final weights and fails if another rank's differs.

The included `FileSystemGradientReducer` is useful for small integration tests because it has no native distributed dependency. It serializes every gradient to shared storage, so its communication cost and storage traffic make it unsuitable for a serious training run.

## Required production data plane

Replace or extend the following components:

### GPU collectives

Implement an `IGradientReducer` backed by a native NCCL integration. Gradients should remain resident on the GPU, collectives must run on managed CUDA streams, and communication should overlap with backward computation through gradient buckets.

### Parameter, gradient, and optimizer sharding

Full data parallelism replicates all parameters and Adam states on every rank. Multi-billion-parameter training needs sharded parameters, gradients, and optimizer states, with explicit gather/reduce-scatter scheduling and a distributed checkpoint representation.

### Tensor and sequence parallelism

Shard large linear projections, attention heads, embeddings, and vocabulary logits across a tensor-parallel group. Long contexts also need sequence/context parallelism so activation memory and attention work do not remain concentrated on one device.

### Pipeline parallelism

Partition transformer blocks into stages, schedule micro-batches across the stages, and control pipeline bubbles. Checkpoint loading must understand stage ownership.

### Precision and kernels

Add BF16 or FP8 autocasting, loss scaling where required, fused optimizer kernels, fused normalization/MLP kernels, activation checkpointing, flash-style attention and sequence packing. Inference already keeps a key-value cache per layer.

### Data and checkpoint services

Use a distributed object store or parallel filesystem with immutable dataset manifests, resumable shard cursors, asynchronous prefetch, data-quality metadata, and atomic distributed checkpoints. Save model, optimizer, scheduler, random-number-generator, data-position, and topology state.

## Control plane

A production deployment also needs:

- A scheduler that assigns ranks, nodes, GPUs, and topology-aware parallel groups.
- Health checks, heartbeat timeouts, rank failure detection, and restart policies.
- Metrics for loss, gradient norm, throughput, memory, communication time, skipped batches, and checkpoint duration.
- Reproducible configuration snapshots and source/version identifiers.
- Evaluation gates, data governance, access controls, audit logs, and deployment rollback.

## Memory implications of the included profiles

The `405b` profile estimates approximately 406.39 billion parameters. Its BF16 weights alone are about 756.95 GiB, while the project's rough unsharded Adam training-state estimate is about 5.91 TiB before activations, temporary workspaces, and communication buffers. Code cannot manufacture that memory or compute; the configured topology and physical cluster must provide it.

## Suggested implementation sequence

1. Build and test `tiny` on one device.
2. Validate two-rank equivalence with `tiny-distributed`.
3. Replace filesystem reduction with NCCL all-reduce and compare numerical results.
4. Add bucketed asynchronous reduction and mixed precision.
5. Add sharded optimizer state and distributed checkpoints.
6. Add tensor/sequence parallel layers.
7. Add pipeline stages and failure recovery.
8. Scale only after correctness, throughput, and restart tests pass at every stage.
