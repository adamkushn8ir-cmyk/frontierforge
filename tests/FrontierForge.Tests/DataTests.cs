using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Tokenization;
using TorchSharp;

namespace FrontierForge.Tests;

public sealed class DataTests
{
    private static string NumberedLines(int count) => string.Concat(Enumerable.Range(0, count).Select(number => $"line {number:D3}\n"));

    private static int[] ReadShards(string directory, string prefix) =>
        [.. Directory.GetFiles(directory, $"{prefix}-*.bin").Order()
            .SelectMany(file => File.ReadAllBytes(file).Chunk(4).Select(bytes => BitConverter.ToInt32(bytes)))];

    [Fact]
    public void TheEndOfEveryFile_IsHeldBackAndNeverTrainedOn()
    {
        using var folder = new TemporaryFolder();
        folder.File("raw/a.txt", NumberedLines(100));
        var config = new AppConfig { Data = new DataConfig { ShardDirectory = Path.Combine(folder.Path, "shards"), ValidationFraction = 0.1 } };

        var manifest = CorpusPreparer.Prepare(Path.Combine(folder.Path, "raw"), config);

        var tokenizer = new Utf8ByteTokenizer();
        var training = tokenizer.Decode(ReadShards(config.Data.ShardDirectory, CorpusPreparer.TrainingPrefix));
        var heldBack = tokenizer.Decode(ReadShards(config.Data.ShardDirectory, CorpusPreparer.ValidationPrefix));
        Assert.Equal(NumberedLines(100), training + heldBack);
        Assert.StartsWith("line 090", heldBack);
        // Every byte is a token, plus one end marker on each side.
        Assert.Equal(810 + 1, manifest.TrainingTokens);
        Assert.Equal(90 + 1, manifest.ValidationTokens);
    }

    [Fact]
    public void TheTokenizer_IsLearnedOnlyFromTextTheModelTrainsOn()
    {
        using var folder = new TemporaryFolder();
        folder.File("raw/a.txt", string.Concat(Enumerable.Repeat("common words here\n", 90)) + string.Concat(Enumerable.Repeat("zyzzyva\n", 10)));
        var config = new AppConfig
        {
            Model = new ModelConfig { VocabSize = 400 },
            Tokenizer = new TokenizerConfig { Kind = TokenizerKind.Bpe },
            Data = new DataConfig { ShardDirectory = Path.Combine(folder.Path, "shards"), ValidationFraction = 0.1 },
        };

        CorpusPreparer.Prepare(Path.Combine(folder.Path, "raw"), config);

        var tokenizer = TokenizerFile.Load(Path.Combine(config.Data.ShardDirectory, TokenizerFile.FileName));
        Assert.Single(tokenizer.Encode("common"));
        // The held-back word repeats ten times, but the tokenizer never saw it.
        Assert.Equal(7, tokenizer.Encode("zyzzyva").Length);
    }

    [Fact]
    public void PreparedText_IsSplitIntoShardsWithoutLosingAToken()
    {
        using var folder = new TemporaryFolder();
        folder.File("raw/a.txt", NumberedLines(300));
        folder.File("raw/ignored.png", "not text");
        var config = new AppConfig { Data = new DataConfig { ShardDirectory = Path.Combine(folder.Path, "shards"), TokensPerShard = 1_000, ValidationFraction = 0 } };

        var manifest = CorpusPreparer.Prepare(Path.Combine(folder.Path, "raw"), config);

        Assert.Equal(2_701, manifest.TrainingTokens);
        Assert.Equal(3, manifest.TrainingShards.Count);
        Assert.Equal(manifest.TrainingTokens, manifest.TrainingShards.Sum(shard => shard.TokenCount));
        Assert.Empty(manifest.ValidationShards);
        Assert.Equal(["a.txt"], manifest.SourceFiles);
    }

    [Fact]
    public void Batches_AskTheModelForTheVeryNextToken()
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder);
        using var dataset = new TokenDataset(config.Data.ShardDirectory, CorpusPreparer.TrainingPrefix, seed: 1);

        var (inputs, targets) = dataset.Batch(step: 0, batchSize: 3, sequenceLength: 8, torch.CPU);

        var x = inputs.data<long>().ToArray();
        var y = targets.data<long>().ToArray();
        for (var row = 0; row < 3; row++) Assert.Equal(x.Skip(row * 8 + 1).Take(7), y.Skip(row * 8).Take(7));
    }

    [Fact]
    public void TheSameStep_AlwaysServesTheSameText()
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder);
        using var first = new TokenDataset(config.Data.ShardDirectory, CorpusPreparer.TrainingPrefix, seed: 1);
        using var second = new TokenDataset(config.Data.ShardDirectory, CorpusPreparer.TrainingPrefix, seed: 1);

        long[] At(TokenDataset dataset, long step) => dataset.Batch(step, 4, 8, torch.CPU).Inputs.data<long>().ToArray();

        // A resumed run builds a new dataset and must carry on with the text it would have seen.
        Assert.Equal(At(first, 41), At(second, 41));
        Assert.NotEqual(At(first, 41), At(first, 42));
    }

    [Fact]
    public void AFolderWithNoText_IsReportedPlainly()
    {
        using var folder = new TemporaryFolder();
        folder.File("raw/picture.png", "not text");

        var error = Assert.Throws<InvalidOperationException>(() => CorpusPreparer.Prepare(Path.Combine(folder.Path, "raw"), new AppConfig { Data = new DataConfig { ShardDirectory = Path.Combine(folder.Path, "shards") } }));

        Assert.Contains(".txt", error.Message);
    }
}
