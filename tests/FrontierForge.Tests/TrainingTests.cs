using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Inference;
using FrontierForge.Model;
using FrontierForge.Reporting;
using FrontierForge.Tokenization;
using FrontierForge.Training;
using TorchSharp;

namespace FrontierForge.Tests;

public sealed class TrainingTests
{
    [Theory]
    [InlineData(TokenizerKind.Bytes, SpecialTokens.FirstMergedToken)]
    [InlineData(TokenizerKind.Bpe, 300)]
    public void Training_TeachesTheModelItsText_AndTheSavedCopyRemembersIt(TokenizerKind tokenizer, int vocabSize)
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder, steps: 300, saveEvery: 300, tokenizer: tokenizer, vocabSize: vocabSize);
        using var validation = new TokenDataset(config.Data.ShardDirectory, CorpusPreparer.ValidationPrefix, seed: 1);
        using var untrained = Small.Untrained(config: config.Model);
        var before = Evaluator.Loss(untrained, validation, batches: 4, batchSize: 8);

        var result = Small.Train(config);

        using var bundle = ModelBundle.Load(result.RunDirectory, torch.CPU);
        var after = Evaluator.Loss(bundle.Model, validation, batches: 4, batchSize: 8);
        Assert.True(after < before / 4, $"Error on held-back text only went from {before:F2} to {after:F2}.");
        Assert.Equal(300, bundle.Info.Step);

        var text = new TextGenerator(bundle.Model, bundle.Tokenizer).Generate("the cat", new GenerationOptions { MaxNewTokens = 30, Temperature = 0 }).Text;
        Assert.StartsWith(" sat on the", text);
    }

    [Fact]
    public void ARun_RecordsHeldOutErrorAndASample_AndPointsAtItsBestCheckpoint()
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder, steps: 60, saveEvery: 20);
        var log = new List<string>();

        var result = Small.Train(config, log: log);

        var entries = MetricsLog.Read(Path.Combine(result.RunDirectory, MetricsLog.FileName));
        Assert.Equal([20, 40, 60], entries.Select(entry => entry.Step));
        Assert.All(entries, entry => Assert.NotNull(entry.ValidationLoss));
        Assert.All(entries, entry => Assert.StartsWith("the cat", entry.Sample));
        Assert.True(entries[^1].ValidationLoss < entries[0].ValidationLoss);
        Assert.Equal(entries.Min(entry => entry.ValidationLoss), result.BestValidationLoss);
        Assert.Contains("held-out", log[^1]);

        var page = File.ReadAllText(RunReport.Write(result.RunDirectory));
        Assert.Contains("<polyline", page);
        Assert.Contains("step 60", page);
        Assert.Contains("--surface-1:#071d16", page);
        Assert.DoesNotContain("/*! house.css */", page);
    }

    [Fact]
    public void StoppingAndResuming_GivesTheSameModelAsNeverStopping()
    {
        using var folder = new TemporaryFolder();
        var straight = Small.Train(Small.Prepared(folder, steps: 24, saveEvery: 12, run: "straight"));

        // The same run cut off after step 12: copy its halfway checkpoint somewhere new and carry on.
        var interrupted = Small.Prepared(folder, steps: 24, saveEvery: 12, run: "interrupted");
        var halfway = Path.Combine(interrupted.Training.CheckpointDirectory, "test", "step-0000012");
        Directory.CreateDirectory(halfway);
        foreach (var file in Directory.GetFiles(Path.Combine(straight.RunDirectory, "step-0000012"))) File.Copy(file, Path.Combine(halfway, Path.GetFileName(file)));
        var resumed = Small.Train(interrupted, resumeFrom: halfway);

        Assert.Equal(
            Small.Weights(Path.Combine(straight.RunDirectory, "step-0000024")),
            Small.Weights(Path.Combine(resumed.RunDirectory, "step-0000024")));
    }

    [Fact]
    public void ResumingARunFolder_CarriesOnFromItsNewestCheckpoint_NotItsBest()
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder, steps: 30, saveEvery: 10);
        var first = Small.Train(config);
        // Pretend the first checkpoint scored best, as happens once a model starts to memorise.
        File.WriteAllText(Path.Combine(first.RunDirectory, ModelBundle.BestPointer), """{ "step": 10, "directory": "step-0000010", "validationLoss": 0.01 }""");
        var log = new List<string>();

        Small.Train(Small.Prepared(folder, steps: 40, saveEvery: 10), resumeFrom: first.RunDirectory, log: log);

        Assert.Equal("Resuming from step 30.", log[0]);
        Assert.Equal(ModelBundle.Resolve(first.RunDirectory), Path.Combine(first.RunDirectory, "step-0000010"));
    }

    [Fact]
    public void StartingFromATrainedModel_BeginsWithWhatItAlreadyKnows()
    {
        using var folder = new TemporaryFolder();
        var trained = Small.Train(Small.Prepared(folder, run: "first"));
        var fresh = new List<string>();
        var continued = new List<string>();

        Small.Train(Small.Prepared(folder, steps: 2, saveEvery: 2, run: "fresh"), log: fresh);
        Small.Train(Small.Prepared(folder, steps: 2, saveEvery: 2, run: "continued"), startFrom: trained.RunDirectory, log: continued);

        static double Loss(List<string> log) => double.Parse(log[^1].Split("loss ")[1].Split(' ')[0], System.Globalization.CultureInfo.InvariantCulture);
        Assert.True(Loss(continued) < Loss(fresh) / 4, $"{Loss(continued)} against {Loss(fresh)}");
    }

    [Fact]
    public void OldCheckpoints_AreCleared_ButTheBestOneIsKept()
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder, steps: 60, saveEvery: 10);

        var result = Small.Train(config);

        var kept = Directory.GetDirectories(result.RunDirectory, "step-*").Select(Path.GetFileName).Order().ToArray();
        Assert.InRange(kept.Length, 3, 4);
        Assert.Contains("step-0000060", kept);
        Assert.True(Directory.Exists(ModelBundle.Resolve(result.RunDirectory)));
    }

    [Fact]
    public void TrainingBeforePreparing_SaysWhatToDo()
    {
        using var folder = new TemporaryFolder();
        var config = Small.Prepared(folder);
        foreach (var shard in Directory.GetFiles(config.Data.ShardDirectory, "*.bin")) File.Delete(shard);

        var error = Assert.Throws<InvalidOperationException>(() => Small.Train(config));

        Assert.Contains("prepare", error.Message);
    }

    [Fact]
    public void ScoringText_RanksFamiliarTextAboveNonsense()
    {
        using var folder = new TemporaryFolder();
        var result = Small.Train(Small.Prepared(folder));
        using var bundle = ModelBundle.Load(result.RunDirectory, torch.CPU);

        TextScore Score(string text) => Evaluator.Score(bundle.Model, bundle.Tokenizer.Encode(text), System.Text.Encoding.UTF8.GetByteCount(text));
        var familiar = Score(string.Concat(Enumerable.Repeat(Small.Text, 3)));
        var nonsense = Score("qzx jvw kpf bgh ymd, xcv nrt wqz! lkj hgf dsa poi uyt rew");

        Assert.True(familiar.BitsPerByte < 1, $"Familiar text cost {familiar.BitsPerByte:F2} bits a byte.");
        Assert.True(nonsense.BitsPerByte > familiar.BitsPerByte * 4);
        Assert.Equal(Math.Exp(familiar.Loss), familiar.Perplexity, 6);
    }
}
