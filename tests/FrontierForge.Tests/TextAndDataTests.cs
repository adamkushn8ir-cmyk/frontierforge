using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Inference;
using FrontierForge.Tokenization;
using FrontierForge.Training;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Tests;

public sealed class TextAndDataTests
{
    [Theory]
    [InlineData("Once upon a time")]
    [InlineData("naïve café, 東京, 🎾")]
    [InlineData("")]
    public void Tokenizer_GivesBackExactlyWhatItWasGiven(string text)
    {
        var tokenizer = new Utf8ByteTokenizer();

        var tokens = tokenizer.Encode(text, addBos: true, addEos: true);

        Assert.Equal(Utf8ByteTokenizer.BosToken, tokens[0]);
        Assert.Equal(Utf8ByteTokenizer.EosToken, tokens[^1]);
        Assert.Equal(text, tokenizer.Decode(tokens));
    }

    [Fact]
    public void LearningRate_WarmsUpThenFallsToItsMinimum()
    {
        double At(int step) => LearningRateSchedule.Cosine(step, totalSteps: 100, warmupSteps: 10, maximum: 1.0, minimum: 0.1);

        Assert.Equal(0.1, At(0), 6);
        Assert.Equal(1.0, At(9), 6);
        Assert.True(At(30) > At(60) && At(60) > At(90));
        Assert.Equal(0.1, At(100), 6);
    }

    [Fact]
    public void PreparedText_IsSplitIntoShardsWithoutLosingAToken()
    {
        using var folder = new TemporaryFolder();
        var input = Directory.CreateDirectory(Path.Combine(folder.Path, "raw")).FullName;
        var output = Path.Combine(folder.Path, "shards");
        File.WriteAllText(Path.Combine(input, "a.txt"), string.Concat(Enumerable.Repeat("a line of text\n", 200)));
        File.WriteAllText(Path.Combine(input, "ignored.png"), "not text");

        var manifest = CorpusSharder.Build(input, output, tokensPerShard: 1_000, [".txt"]);

        // Each line is 15 bytes plus an end marker.
        Assert.Equal(200 * 16, manifest.TotalTokens);
        Assert.Equal(4, manifest.Shards.Count);
        Assert.Equal(manifest.TotalTokens, manifest.Shards.Sum(shard => shard.TokenCount));
        Assert.Single(manifest.SourceFiles);
    }

    [Fact]
    public void Batches_AskTheModelForTheVeryNextToken()
    {
        using var folder = new TemporaryFolder();
        var input = Directory.CreateDirectory(Path.Combine(folder.Path, "raw")).FullName;
        var output = Path.Combine(folder.Path, "shards");
        File.WriteAllText(Path.Combine(input, "a.txt"), "abcdefghijklmnopqrstuvwxyz abcdefghijklmnopqrstuvwxyz\n");
        CorpusSharder.Build(input, output, tokensPerShard: 1_000, [".txt"]);

        using var dataset = new BinaryTokenDataset(output, seed: 1, rank: 0);
        var (inputs, targets) = dataset.NextBatch(batchSize: 3, sequenceLength: 8, torch.CPU);

        var x = inputs.data<long>().ToArray();
        var y = targets.data<long>().ToArray();

        for (var row = 0; row < 3; row++)
        {
            Assert.Equal(x.Skip(row * 8 + 1).Take(7), y.Skip(row * 8).Take(7));
        }
    }

    [Theory]
    [InlineData(63, 2)]
    [InlineData(4, 2)]
    public void AModelThatCannotBeBuilt_IsRejectedBeforeTraining(int embeddingSize, int heads)
    {
        var config = new ModelConfig { EmbeddingSize = embeddingSize, Heads = heads };

        Assert.Throws<InvalidOperationException>(config.Validate);
    }

    [Fact]
    public void EveryBundledConfiguration_IsValid()
    {
        var folder = Path.Combine(RepositoryRoot(), "configs");
        var files = Directory.GetFiles(folder, "*.json");

        Assert.NotEmpty(files);
        Assert.All(files, file => AppConfig.Load(file));
    }

    [Fact]
    public void AnUnreasonableGenerationRequest_IsRefused()
    {
        Assert.Throws<ArgumentException>(new GenerationRequest { Prompt = " " }.Validate);
        Assert.Throws<ArgumentOutOfRangeException>(new GenerationRequest { Prompt = "Hi", MaxNewTokens = 5_000 }.Validate);
        Assert.Throws<ArgumentOutOfRangeException>(new GenerationRequest { Prompt = "Hi", Temperature = 0 }.Validate);
    }

    private static string RepositoryRoot()
    {
        var folder = new DirectoryInfo(AppContext.BaseDirectory);

        while (folder is not null && !File.Exists(Path.Combine(folder.FullName, "FrontierForge.sln")))
        {
            folder = folder.Parent;
        }

        return folder?.FullName ?? throw new DirectoryNotFoundException("The repository root was not found.");
    }
}

internal sealed class TemporaryFolder : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory("frontierforge-tests-").FullName;

    public void Dispose() => Directory.Delete(Path, recursive: true);
}
