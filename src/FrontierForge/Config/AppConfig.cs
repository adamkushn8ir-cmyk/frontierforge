using System.Text.Json;
using System.Text.Json.Serialization;
using FrontierForge.Tokenization;

namespace FrontierForge.Config;

public sealed class AppConfig
{
    public ModelConfig Model { get; init; } = new();
    public TokenizerConfig Tokenizer { get; init; } = new();
    public TrainingConfig Training { get; init; } = new();
    public DataConfig Data { get; init; } = new();
    public ClusterConfig Cluster { get; init; } = new();

    public static readonly JsonSerializerOptions Json = new()
    {
        PropertyNameCaseInsensitive = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
    };

    public static AppConfig Load(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException("Configuration file not found.", path);
        var result = JsonSerializer.Deserialize<AppConfig>(File.ReadAllText(path), Json)
            ?? throw new InvalidDataException("The configuration file was empty or invalid.");
        result.Validate();
        return result;
    }

    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        File.WriteAllText(path, JsonSerializer.Serialize(this, Json));
    }

    public void Validate()
    {
        Model.Validate();
        Training.Validate();
        Data.Validate();
        Cluster.Validate();
        if (Tokenizer.Kind == TokenizerKind.Bytes && Model.VocabSize != SpecialTokens.FirstMergedToken)
            throw new InvalidOperationException($"The byte tokenizer needs model.vocabSize={SpecialTokens.FirstMergedToken}.");
    }
}

public sealed class ModelConfig
{
    public string Name { get; init; } = "frontierforge";
    public int VocabSize { get; init; } = SpecialTokens.FirstMergedToken;
    public int ContextLength { get; init; } = 512;
    public int Layers { get; init; } = 8;
    public int Heads { get; init; } = 8;
    public int EmbeddingSize { get; init; } = 512;
    public int MlpMultiplier { get; init; } = 4;
    public double Dropout { get; init; }
    public bool TieEmbeddings { get; init; } = true;

    [JsonIgnore] public int HeadSize => EmbeddingSize / Heads;

    /// <summary>
    /// A gated feed-forward layer has three weight tables where the classic one has two, so its
    /// width is cut to two thirds to keep the layer the same size overall.
    /// </summary>
    [JsonIgnore] public int MlpHiddenSize => Math.Max(8, (int)(2L * MlpMultiplier * EmbeddingSize / 3 / 8 * 8));

    public void Validate()
    {
        if (VocabSize < SpecialTokens.FirstMergedToken)
            throw new InvalidOperationException($"vocabSize must be at least {SpecialTokens.FirstMergedToken}.");
        if (ContextLength < 8) throw new InvalidOperationException("contextLength must be at least 8.");
        if (Layers < 1 || Heads < 1 || EmbeddingSize < 8) throw new InvalidOperationException("Model dimensions must be positive.");
        if (EmbeddingSize % Heads != 0) throw new InvalidOperationException("embeddingSize must be divisible by heads.");
        if (HeadSize % 2 != 0) throw new InvalidOperationException("embeddingSize / heads must be even, because positions are encoded by rotating pairs of numbers.");
        if (MlpMultiplier < 1) throw new InvalidOperationException("mlpMultiplier must be at least 1.");
        if (Dropout is < 0 or >= 1) throw new InvalidOperationException("dropout must be at least 0 and below 1.");
    }
}

public enum TokenizerKind { Bytes, Bpe }

public sealed class TokenizerConfig
{
    public TokenizerKind Kind { get; init; } = TokenizerKind.Bytes;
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

    /// <summary>How often to score the model on text it never trains on. 0 uses saveEvery.</summary>
    public int EvaluateEvery { get; init; }
    public int EvaluationBatches { get; init; } = 8;

    /// <summary>What the model is asked to continue at each evaluation, so its progress can be read.</summary>
    public string SamplePrompt { get; init; } = "";
    public int SampleTokens { get; init; } = 80;
    public string CheckpointDirectory { get; init; } = "checkpoints";

    [JsonIgnore] public int EvaluationInterval => EvaluateEvery > 0 ? EvaluateEvery : SaveEvery;

    public void Validate()
    {
        if (Steps < 1 || MicroBatchSize < 1 || GradientAccumulationSteps < 1) throw new InvalidOperationException("Training counts must be positive.");
        if (LearningRate <= 0 || MinLearningRate < 0) throw new InvalidOperationException("Learning rates must be valid.");
        if (WarmupSteps < 0 || LogEvery < 1 || SaveEvery < 1 || EvaluateEvery < 0) throw new InvalidOperationException("Training intervals must be valid.");
        if (EvaluationBatches < 1 || SampleTokens < 0) throw new InvalidOperationException("Evaluation settings must be valid.");
    }
}

public sealed class DataConfig
{
    public string ShardDirectory { get; init; } = "data/shards";
    public long TokensPerShard { get; init; } = 10_000_000;
    public string[] Extensions { get; init; } = [".txt", ".md", ".jsonl", ".csv"];

    /// <summary>The share of every file, taken from its end, that the model is tested on and never trains on.</summary>
    public double ValidationFraction { get; init; } = 0.05;

    public void Validate()
    {
        if (TokensPerShard < 1_000) throw new InvalidOperationException("tokensPerShard must be at least 1000.");
        if (ValidationFraction is < 0 or > 0.5) throw new InvalidOperationException("validationFraction must be between 0 and 0.5.");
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
