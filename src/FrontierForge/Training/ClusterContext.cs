using FrontierForge.Config;

namespace FrontierForge.Training;

public sealed record ClusterContext(int WorldSize, int Rank, int LocalRank)
{
    public bool IsDistributed => WorldSize > 1;
    public bool IsPrimary => Rank == 0;

    public static ClusterContext FromEnvironment()
    {
        static int Read(string name, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(name), out var value) ? value : fallback;
        return new ClusterContext(Read("WORLD_SIZE", 1), Read("RANK", 0), Read("LOCAL_RANK", 0));
    }

    public void Validate(ClusterConfig config)
    {
        if (WorldSize < 1 || Rank < 0 || Rank >= WorldSize || LocalRank < 0) throw new InvalidOperationException("Invalid distributed environment variables.");
        if (WorldSize > 1 && config.Backend == DistributedBackend.None)
            throw new InvalidOperationException("WORLD_SIZE is greater than one but cluster.backend is 'none'.");
        var modelParallel = config.TensorParallelSize * config.PipelineParallelSize;
        if (WorldSize % modelParallel != 0)
            throw new InvalidOperationException("WORLD_SIZE must be divisible by tensorParallelSize * pipelineParallelSize.");
        if (modelParallel != 1)
            throw new NotSupportedException("This reference implementation exposes tensor/pipeline parallel configuration but only data parallel execution is implemented. Frontier tensor/pipeline parallelism requires a native CUDA/NCCL backend.");
    }
}
