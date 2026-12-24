using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Inference;
using FrontierForge.Model;
using FrontierForge.Training;
using FrontierForge.Utilities;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Tests;

public sealed class ModelTests
{
    private static readonly ModelConfig Small = new()
    {
        Name = "test",
        ContextLength = 16,
        Layers = 2,
        Heads = 2,
        EmbeddingSize = 32,
    };

    [Fact]
    public void TheModel_CannotSeeTheFuture()
    {
        torch.random.manual_seed(1);
        using var model = new DecoderOnlyTransformer(Small, torch.CPU);
        model.eval();
        using var noGradients = torch.no_grad();

        using var first = torch.tensor(new long[] { 10, 20, 30, 40, 50, 60 }).view(1, 6);
        using var second = torch.tensor(new long[] { 10, 20, 30, 99, 98, 97 }).view(1, 6);

        var before = model.forward(first).narrow(1, 0, 3);
        var after = model.forward(second).narrow(1, 0, 3);
        var laterBefore = model.forward(first).narrow(1, 3, 3);
        var laterAfter = model.forward(second).narrow(1, 3, 3);

        // Changing later words must leave every earlier prediction alone, or training is cheating.
        Assert.True(torch.allclose(before, after, rtol: 1e-4, atol: 1e-5));
        Assert.False(torch.allclose(laterBefore, laterAfter, rtol: 1e-4, atol: 1e-5));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheSizeEstimate_MatchesTheRealModel(bool tieEmbeddings)
    {
        var config = new ModelConfig
        {
            Name = "test",
            ContextLength = 16,
            Layers = 2,
            Heads = 2,
            EmbeddingSize = 32,
            TieEmbeddings = tieEmbeddings,
        };
        using var model = new DecoderOnlyTransformer(config, torch.CPU);

        var estimate = ScaleEstimator.Estimate(config, new TrainingConfig(), worldSize: 1);

        Assert.Equal(model.parameters().Sum(parameter => parameter.numel()), estimate.Parameters);
    }

    [Fact]
    public void Training_TeachesTheModelItsText_AndTheSavedCopyRemembersIt()
    {
        using var folder = new TemporaryFolder();
        var raw = Directory.CreateDirectory(Path.Combine(folder.Path, "raw")).FullName;
        File.WriteAllText(Path.Combine(raw, "a.txt"), string.Concat(Enumerable.Repeat("the cat sat on the mat and the cat sat on the mat\n", 40)));

        var config = new AppConfig
        {
            Model = Small,
            Training = new TrainingConfig
            {
                Device = "cpu",
                Steps = 150,
                MicroBatchSize = 8,
                GradientAccumulationSteps = 1,
                LearningRate = 5e-3,
                MinLearningRate = 5e-4,
                WarmupSteps = 10,
                LogEvery = 150,
                SaveEvery = 150,
                CheckpointDirectory = Path.Combine(folder.Path, "checkpoints"),
            },
            Data = new DataConfig { ShardDirectory = Path.Combine(folder.Path, "shards") },
        };
        CorpusSharder.Build(raw, config.Data.ShardDirectory, config.Data.TokensPerShard, config.Data.Extensions);

        torch.random.manual_seed(1);
        using var untrained = new DecoderOnlyTransformer(Small, torch.CPU);
        var lossBefore = Loss(untrained, config);

        new Trainer(config, new ClusterContext(WorldSize: 1, Rank: 0, LocalRank: 0), torch.CPU).Run();

        using var restored = new DecoderOnlyTransformer(Small, torch.CPU);
        restored.load(Path.Combine(config.Training.CheckpointDirectory, "test-step-0000000150.dat"));
        var lossAfter = Loss(restored, config);

        Assert.True(lossAfter < lossBefore / 4, $"Loss only went from {lossBefore:F2} to {lossAfter:F2}.");

        torch.random.manual_seed(1);
        var text = new TextGenerator().Generate(restored, "the cat", maximumNewTokens: 40, temperature: 0.2, topK: 5);
        Assert.Contains("the cat sat on the mat", text, StringComparison.Ordinal);
    }

    private static double Loss(DecoderOnlyTransformer model, AppConfig config)
    {
        model.eval();
        using var noGradients = torch.no_grad();
        using var dataset = new BinaryTokenDataset(config.Data.ShardDirectory, seed: 7, rank: 0);
        var (inputs, targets) = dataset.NextBatch(16, config.Model.ContextLength, torch.CPU);
        return model.ForwardWithLoss(inputs, targets).Loss.item<float>();
    }
}
