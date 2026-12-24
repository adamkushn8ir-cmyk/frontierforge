using System.Text.Json;
using System.Text.Json.Serialization;

namespace FrontierForge.Config;

public sealed class AppConfig
{
    public ModelConfig Model { get; init; } = new();
    public TrainingConfig Training { get; init; } = new();
    public DataConfig Data { get; init; } = new();
    public ClusterConfig Cluster { get; init; } = new();

    public static AppConfig Load(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException("Configuration file not found.", path);
        var json = File.ReadAllText(path);
        var result = JsonSerializer.Deserialize<AppConfig>(json, JsonOptions())
            ?? throw new InvalidDataException("The configuration file was empty or invalid.");
        result.Validate();
        return result;
    }

    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        File.WriteAllText(path, JsonSerializer.Serialize(this, JsonOptions()));
    }

    public void Validate()
    {
        Model.Validate();
        Training.Validate();
        Data.Validate();
        Cluster.Validate();
        if (Model.VocabSize != 259)
            throw new InvalidOperationException("The built-in UTF-8 byte tokenizer requires vocabSize=259.");
    }

    private static JsonSerializerOptions JsonOptions() => new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) }
    };
}

public sealed class ModelConfig
{
    public string Name { get; init; } = "frontierforge";
    public int VocabSize { get; init; } = 259;
    public int ContextLength { get; init; } = 512;
    public int Layers { get; init; } = 8;
    public int Heads { get; init; } = 8;
    public int EmbeddingSize { get; init; } = 512;
    public int MlpMultiplier { get; init; } = 4;
    public double Dropout { get; init; } = 0.0;
    public bool TieEmbeddings { get; init; } = true;

    public void Validate()
    {
        if (VocabSize < 259) throw new ArgumentOutOfRangeException(nameof(VocabSize));
        if (ContextLength < 8) throw new ArgumentOutOfRangeException(nameof(ContextLength));
        if (Layers < 1 || Heads < 1 || EmbeddingSize < 8) throw new InvalidOperationException("Model dimensions must be positive.");
        if (EmbeddingSize % Heads != 0) throw new InvalidOperationException("embeddingSize must be divisible by heads.");
        if (MlpMultiplier < 1) throw new ArgumentOutOfRangeException(nameof(MlpMultiplier));
        if (Dropout is < 0 or >= 1) throw new ArgumentOutOfRangeException(nameof(Dropout));
    }
}

public sealed class TrainingConfig
{
    public string Device { get; init; } = "auto";
    public int Seed { get; init; } = 1337;
    public int Steps { get; init; } = 10_000;
    public int MicroBatchSize { get; init; } = 4;
    public int GradientAccumulationSteps { get; init; } = 8;
    public double LearningRate { get; init; } = 3e-4;
    public double MinLearningRate { get; init; } = 3e-5;
    public int WarmupSteps { get; init; } = 500;
    public double WeightDecay { get; init; } = 0.1;
    public double GradientClip { get; init; } = 1.0;
    public int LogEvery { get; init; } = 10;
    public int SaveEvery { get; init; } = 500;
    public string CheckpointDirectory { get; init; } = "checkpoints";
    public string? ResumeCheckpoint { get; init; }

    public void Validate()
    {
        if (Steps < 1 || MicroBatchSize < 1 || GradientAccumulationSteps < 1) throw new InvalidOperationException("Training counts must be positive.");
        if (LearningRate <= 0 || MinLearningRate < 0) throw new InvalidOperationException("Learning rates must be valid.");
        if (WarmupSteps < 0 || LogEvery < 1 || SaveEvery < 1) throw new InvalidOperationException("Training intervals must be valid.");
    }
}

public sealed class DataConfig
{
    public string ShardDirectory { get; init; } = "data/shards";
    public long TokensPerShard { get; init; } = 10_000_000;
    public string[] Extensions { get; init; } = [".txt", ".md", ".jsonl", ".csv"];

    public void Validate()
    {
        if (TokensPerShard < 1_000) throw new ArgumentOutOfRangeException(nameof(TokensPerShard));
    }
}

public enum DistributedBackend { None, FileSystem }

public sealed class ClusterConfig
{
    public DistributedBackend Backend { get; init; } = DistributedBackend.None;
    public string SynchronizationDirectory { get; init; } = "distributed-sync";
    public int BarrierTimeoutSeconds { get; init; } = 3600;
    public int TensorParallelSize { get; init; } = 1;
    public int PipelineParallelSize { get; init; } = 1;

    public void Validate()
    {
        if (BarrierTimeoutSeconds < 10 || TensorParallelSize < 1 || PipelineParallelSize < 1)
            throw new InvalidOperationException("Cluster values must be positive.");
    }
}
