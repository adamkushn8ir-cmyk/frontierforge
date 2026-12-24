using FrontierForge.Config;
using FrontierForge.Model;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Tests;

public sealed class ModelTests
{
    [Fact]
    public void TheModel_CannotSeeTheFuture()
    {
        using var model = Small.Untrained();
        using var noGradients = torch.no_grad();
        using var first = torch.tensor(new long[] { 10, 20, 30, 40, 50, 60 }).view(1, 6);
        using var second = torch.tensor(new long[] { 10, 20, 30, 99, 98, 97 }).view(1, 6);

        var before = model.forward(first);
        var after = model.forward(second);

        // Changing later words must leave every earlier prediction alone, or training is cheating.
        Assert.True(torch.allclose(before.narrow(1, 0, 3), after.narrow(1, 0, 3), rtol: 1e-4, atol: 1e-5));
        Assert.False(torch.allclose(before.narrow(1, 3, 3), after.narrow(1, 3, 3), rtol: 1e-4, atol: 1e-5));
    }

    [Fact]
    public void TheModel_KnowsWhatOrderWordsCameIn()
    {
        using var model = Small.Untrained();
        using var noGradients = torch.no_grad();
        using var one = torch.tensor(new long[] { 10, 20, 30, 40 }).view(1, 4);
        using var swapped = torch.tensor(new long[] { 20, 10, 30, 40 }).view(1, 4);

        var last = model.forward(one).select(1, 3);
        var lastSwapped = model.forward(swapped).select(1, 3);

        // The same words in another order must not look the same, or "dog bites man" is "man bites dog".
        Assert.False(torch.allclose(last, lastSwapped, rtol: 1e-4, atol: 1e-5));
    }

    [Theory]
    [InlineData(new[] { 8 })]
    [InlineData(new[] { 1, 1, 1, 1, 1, 1, 1, 1 })]
    [InlineData(new[] { 4, 1, 3 })]
    [InlineData(new[] { 1, 5, 2 })]
    public void TheCache_GivesTheSameScoresAsWorkingEverythingOutAgain(int[] chunks)
    {
        using var model = Small.Untrained();
        using var noGradients = torch.no_grad();
        var tokens = new long[] { 5, 77, 200, 31, 31, 9, 140, 66 };
        using var all = torch.tensor(tokens).view(1, tokens.Length);
        var expected = model.forward(all);

        using var cache = model.NewCache();
        var pieces = new List<Tensor>();
        var start = 0;
        foreach (var length in chunks)
        {
            using var chunk = torch.tensor(tokens.AsSpan(start, length).ToArray()).view(1, length);
            pieces.Add(model.Forward(chunk, cache));
            start += length;
        }

        Assert.Equal(tokens.Length, cache.Length);
        Assert.True(torch.allclose(expected, torch.cat(pieces, dim: 1), rtol: 1e-4, atol: 1e-5));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheSizeEstimate_MatchesTheRealModel(bool tieEmbeddings)
    {
        var config = new ModelConfig { ContextLength = 16, Layers = 3, Heads = 2, EmbeddingSize = 40, VocabSize = 300, MlpMultiplier = 3, TieEmbeddings = tieEmbeddings };
        using var model = new DecoderOnlyTransformer(config, torch.CPU);

        var estimate = ScaleEstimator.Estimate(config, new TrainingConfig(), worldSize: 1);

        Assert.Equal(model.parameters().DistinctBy(parameter => parameter.Handle).Sum(parameter => parameter.numel()), estimate.Parameters);
    }

    [Fact]
    public void TextLongerThanTheContext_IsRefused()
    {
        using var model = Small.Untrained();
        using var tooLong = torch.zeros(1, Small.Model.ContextLength + 1, dtype: ScalarType.Int64);

        Assert.Throws<ArgumentOutOfRangeException>(() => model.forward(tooLong));
    }

    [Theory]
    [InlineData(63, 2)]   // does not divide by the heads
    [InlineData(36, 4)]   // each head would be 9 wide, and positions rotate numbers in pairs
    [InlineData(4, 2)]    // too small
    public void AModelThatCannotBeBuilt_IsRejectedBeforeTraining(int embeddingSize, int heads)
    {
        var config = new ModelConfig { EmbeddingSize = embeddingSize, Heads = heads };

        Assert.Throws<InvalidOperationException>(config.Validate);
    }

    [Fact]
    public void EveryBundledConfiguration_IsValid()
    {
        var folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (folder is not null && !File.Exists(Path.Combine(folder.FullName, "FrontierForge.sln"))) folder = folder.Parent;
        var files = Directory.GetFiles(Path.Combine(folder!.FullName, "configs"), "*.json");

        Assert.NotEmpty(files);
        Assert.All(files, file => AppConfig.Load(file));
    }
}
