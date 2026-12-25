using FrontierForge.Inference;
using FrontierForge.Tokenization;
using TorchSharp;

namespace FrontierForge.Tests;

/// <summary>What the model reports about each token it writes: how sure it was, what else it weighed up, and where it was looking.</summary>
public sealed class InsideTests
{
    private static readonly Utf8ByteTokenizer Bytes = new();
    private static readonly GenerationOptions Watching = new() { MaxNewTokens = 12, Temperature = 1.0, Seed = 3, Alternatives = 5, Attention = true };

    private static TokenStep[] Steps(GenerationOptions options, string prompt = "hello")
    {
        using var model = Small.Untrained();
        return [.. new TextGenerator(model, Bytes).Steps(Bytes.Encode(prompt), options, default)];
    }

    [Fact]
    public void EveryToken_ComesWithItsProbability_AndItsRivalsLikeliestFirst()
    {
        var steps = Steps(Watching);

        Assert.Equal(12, steps.Length);
        Assert.All(steps, step =>
        {
            Assert.InRange(step.Probability, 0.0, 1.0);
            Assert.Equal(5, step.Alternatives.Count);
            Assert.Equal(step.Alternatives.OrderByDescending(other => other.Probability), step.Alternatives);
            Assert.InRange(step.Alternatives.Sum(other => other.Probability), 0.0, 1.0001);
            Assert.Equal(5, step.Alternatives.Select(other => other.Token).Distinct().Count());
        });
    }

    [Fact]
    public void AlwaysTakingTheLikeliest_WritesTheFirstRivalEveryTime()
    {
        var steps = Steps(Watching with { Temperature = 0 });

        Assert.All(steps, step =>
        {
            Assert.Equal(step.Alternatives[0].Token, step.Token);
            Assert.Equal(step.Alternatives[0].Probability, step.Probability);
        });
    }

    [Fact]
    public void TheProbabilities_AreWhatTheModelBelieved_WhateverTheSettingsThenDid()
    {
        // The first token is chosen from the same scores in both runs. Only the choosing differs.
        var careful = Steps(Watching with { Temperature = 0 })[0];
        var wild = Steps(Watching with { Temperature = 3, TopK = 2 })[0];

        Assert.Equal(careful.Alternatives.Select(other => other.Token), wild.Alternatives.Select(other => other.Token));
        Assert.Equal(careful.Alternatives.Select(other => other.Probability), wild.Alternatives.Select(other => other.Probability));
    }

    [Fact]
    public void AMarkerThatIsNeverWritten_IsNeverOfferedAsARival()
    {
        var steps = Steps(Watching with { Alternatives = GenerationOptions.MaximumAlternatives, MaxNewTokens = 30 });

        Assert.DoesNotContain(steps.SelectMany(step => step.Alternatives), other => other.Token is SpecialTokens.Bos or SpecialTokens.Pad);
    }

    [Fact]
    public void WithNothingAskedFor_NothingExtraIsReported_AndTheSameTextIsWritten()
    {
        var plain = Steps(Watching with { Alternatives = 0, Attention = false });
        var watched = Steps(Watching);

        Assert.All(plain, step => Assert.True(step.Alternatives.Count == 0 && step.Looked.Count == 0 && double.IsNaN(step.Probability)));
        Assert.Equal(watched.Select(step => step.Token), plain.Select(step => step.Token));
    }

    [Fact]
    public void WhereTheNewestTokenLooked_AddsUpToOne_AcrossItselfAndEverythingBefore()
    {
        using var model = Small.Untrained();
        using var cache = model.NewCache();
        cache.Watching = true;
        using var noGradients = torch.no_grad();
        using var input = torch.tensor(Bytes.Encode("hello").Select(token => (long)token).ToArray()).view(1, 5);

        using var first = model.Forward(input, cache);
        var afterPrompt = cache.Looked();
        using var next = torch.tensor(new long[] { 'x' }).view(1, 1);
        using var second = model.Forward(next, cache);
        var afterOneMore = cache.Looked();

        Assert.Equal(5, afterPrompt.Length);
        Assert.Equal(6, afterOneMore.Length);
        Assert.Equal(1f, afterPrompt.Sum(), 4);
        Assert.Equal(1f, afterOneMore.Sum(), 4);
        Assert.All(afterOneMore, share => Assert.InRange(share, 0f, 1f));
    }

    [Fact]
    public void NotWatching_NotesNothing()
    {
        using var model = Small.Untrained();
        using var cache = model.NewCache();
        using var noGradients = torch.no_grad();
        using var input = torch.tensor(new long[] { 'a', 'b' }).view(1, 2);

        using var logits = model.Forward(input, cache);

        Assert.Empty(cache.Looked());
    }

    [Fact]
    public void ATokenOnlyEverLooksBack_AndItsPlaceCountsOnFromThePrompt()
    {
        // Longer than the context of 16, so the oldest tokens fall away part-way through.
        var steps = Steps(Watching with { MaxNewTokens = 40 });

        // The model may end the text early, but not before the context has filled and slid along.
        Assert.True(steps.Length > Small.Model.ContextLength);
        Assert.Equal(Enumerable.Range(5, steps.Length), steps.Select(step => step.Position));
        Assert.All(steps, step =>
        {
            Assert.NotEmpty(step.Looked);
            Assert.All(step.Looked, look => Assert.InRange(look.Position, 0, step.Position - 1));
            Assert.Equal(step.Looked.OrderByDescending(look => look.Share), step.Looked);
            Assert.InRange(step.Looked.Sum(look => look.Share), 0f, 1.0001f);
        });
        // Once the context has slid along, nothing that fell off the front can still be looked at.
        Assert.All(steps[^1].Looked, look => Assert.True(look.Position >= steps[^1].Position - Small.Model.ContextLength));
    }

    [Fact]
    public void WatchingWithTheCache_SeesTheSameAsWorkingEverythingOutAgain()
    {
        var cached = Steps(Watching with { Temperature = 0, MaxNewTokens = 24 });
        var uncached = Steps(Watching with { Temperature = 0, MaxNewTokens = 24, UseCache = false });

        Assert.Equal(uncached.Select(step => step.Token), cached.Select(step => step.Token));
        for (var index = 0; index < cached.Length; index++)
        {
            Assert.Equal(uncached[index].Probability, cached[index].Probability, 4);
            var expected = uncached[index].Looked.ToDictionary(look => look.Position, look => look.Share);
            // A share right on the cut-off can make the list on one side but not the other. Anything clearly above it must match.
            foreach (var look in cached[index].Looked.Where(look => look.Share > 0.03f))
            {
                Assert.True(expected.TryGetValue(look.Position, out var share), $"Token {index} looked at {look.Position} with the cache but not without.");
                Assert.Equal(share, look.Share, 3);
            }
        }
    }

    [Fact]
    public void TheWrittenPieces_CarryEveryToken_AndReadTheSameAsThePlainText()
    {
        using var model = Small.Untrained();
        var generator = new TextGenerator(model, Bytes);
        var options = Watching with { MaxNewTokens = 30 };

        var run = generator.Start("hello", options);
        var written = run.Written.ToList();

        Assert.Equal(generator.Generate("hello", options).Text, string.Concat(written.Select(piece => piece.Text)));
        Assert.Equal(30, written.Sum(piece => piece.Steps.Count));
        Assert.Equal(["h", "e", "l", "l", "o"], run.PromptPieces);
    }

    [Fact]
    public void AnEmptyPrompt_StartsFromOneUnseenMarker_SoPlacesStartAtOne()
    {
        using var model = Small.Untrained();
        var run = new TextGenerator(model, Bytes).Start("", Watching with { MaxNewTokens = 3 });

        var steps = run.Written.SelectMany(piece => piece.Steps).ToList();

        Assert.Equal([""], run.PromptPieces);
        Assert.Equal([1, 2, 3], steps.Select(step => step.Position));
    }

    [Fact]
    public void AskingForTooManyRivals_IsRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => (Watching with { Alternatives = 21 }).Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => (Watching with { Alternatives = -1 }).Validate());
    }
}
