using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Model;
using FrontierForge.Tokenization;
using FrontierForge.Training;
using TorchSharp;

namespace FrontierForge.Tests;

internal sealed class TemporaryFolder : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory("frontierforge-tests-").FullName;

    public string File(string name, string text)
    {
        var path = System.IO.Path.Combine(Path, name);
        Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path)!);
        System.IO.File.WriteAllText(path, text);
        return path;
    }

    public void Dispose() => Directory.Delete(Path, recursive: true);
}

internal static class Small
{
    public const string Text = "the cat sat on the mat and the dog sat on the log\n";

    public static readonly ModelConfig Model = new()
    {
        Name = "test",
        ContextLength = 16,
        Layers = 2,
        Heads = 2,
        EmbeddingSize = 32,
    };

    public static DecoderOnlyTransformer Untrained(int seed = 1, ModelConfig? config = null)
    {
        torch.random.manual_seed(seed);
        var model = new DecoderOnlyTransformer(config ?? Model, torch.CPU);
        model.eval();
        return model;
    }

    /// <summary>A config whose data and checkpoints live inside <paramref name="folder"/>, with its text already prepared.</summary>
    public static AppConfig Prepared(TemporaryFolder folder, string? text = null, int steps = 150, int saveEvery = 150, TokenizerKind tokenizer = TokenizerKind.Bytes, int vocabSize = SpecialTokens.FirstMergedToken, string run = "run")
    {
        var config = new AppConfig
        {
            Model = new ModelConfig { Name = "test", ContextLength = 16, Layers = 2, Heads = 2, EmbeddingSize = 32, VocabSize = vocabSize },
            Tokenizer = new TokenizerConfig { Kind = tokenizer },
            Training = new TrainingConfig
            {
                Device = "cpu",
                Steps = steps,
                MicroBatchSize = 8,
                GradientAccumulationSteps = 1,
                LearningRate = 5e-3,
                MinLearningRate = 5e-4,
                WarmupSteps = 10,
                LogEvery = saveEvery,
                SaveEvery = saveEvery,
                EvaluationBatches = 2,
                SamplePrompt = "the cat",
                SampleTokens = 12,
                CheckpointDirectory = Path.Combine(folder.Path, run),
            },
            Data = new DataConfig { ShardDirectory = Path.Combine(folder.Path, "shards"), TokensPerShard = 1_000_000, ValidationFraction = 0.1 },
        };
        if (!Directory.Exists(config.Data.ShardDirectory))
        {
            folder.File("raw/a.txt", text ?? string.Concat(Enumerable.Repeat(Text, 60)));
            CorpusPreparer.Prepare(Path.Combine(folder.Path, "raw"), config);
        }
        return config;
    }

    public static TrainingResult Train(AppConfig config, string? resumeFrom = null, string? startFrom = null, List<string>? log = null) =>
        new Trainer(config, new ClusterContext(WorldSize: 1, Rank: 0, LocalRank: 0), torch.CPU).Run(resumeFrom, startFrom, line => log?.Add(line));

    public static float[] Weights(string modelDirectory)
    {
        using var bundle = ModelBundle.Load(modelDirectory, torch.CPU);
        return [.. bundle.Model.parameters().SelectMany(parameter => parameter.detach().cpu().data<float>().ToArray())];
    }
}
