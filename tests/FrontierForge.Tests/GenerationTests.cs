using FrontierForge.Config;
using FrontierForge.Inference;
using FrontierForge.Tokenization;

namespace FrontierForge.Tests;

public sealed class GenerationTests
{
    private static readonly Utf8ByteTokenizer Bytes = new();

    [Fact]
    public void TheSameSeed_WritesTheSameText()
    {
        using var model = Small.Untrained();
        var generator = new TextGenerator(model, Bytes);
        var options = new GenerationOptions { MaxNewTokens = 30, Temperature = 1.0, Seed = 7 };

        var first = generator.Generate("abc", options).Text;

        Assert.Equal(first, generator.Generate("abc", options).Text);
        Assert.NotEqual(first, generator.Generate("abc", options with { Seed = 8 }).Text);
    }

    [Fact]
    public void WritingWithTheCache_PicksTheSameTokensAsWithout()
    {
        using var model = Small.Untrained();
        var generator = new TextGenerator(model, Bytes);
        // Long enough to fill the context twice, so the cache is thrown away and rebuilt on the way.
        var options = new GenerationOptions { MaxNewTokens = 40, Temperature = 0 };

        var cached = generator.Tokens(Bytes.Encode("hello"), options, default).ToArray();
        var uncached = generator.Tokens(Bytes.Encode("hello"), options with { UseCache = false }, default).ToArray();

        Assert.Equal(40, cached.Length);
        Assert.Equal(uncached, cached);
    }

    [Fact]
    public void APromptLongerThanTheContext_StillWorks()
    {
        using var model = Small.Untrained();
        var prompt = new string('x', Small.Model.ContextLength * 3);

        var result = new TextGenerator(model, Bytes).Generate(prompt, new GenerationOptions { MaxNewTokens = 5, Seed = 1 });

        Assert.Equal(5, result.CompletionTokens);
        Assert.Equal(prompt.Length, result.PromptTokens);
    }

    [Fact]
    public void WritingStops_BeforeAStopSequenceAppears()
    {
        using var model = Small.Untrained();
        var generator = new TextGenerator(model, new LetterTokenizer());
        var options = new GenerationOptions { MaxNewTokens = 60, Temperature = 1.0, Seed = 3 };
        var full = generator.Generate("ab", options);
        var stop = full.Text.Substring(20, 3);

        var stopped = generator.Generate("ab", options with { Stop = [stop] });

        Assert.Equal(TextGenerator.FinishedAtLength, full.FinishReason);
        Assert.Equal(TextGenerator.FinishedAtStop, stopped.FinishReason);
        Assert.Equal(full.Text[..full.Text.IndexOf(stop, StringComparison.Ordinal)], stopped.Text);
        // Arriving in pieces must not change the text, even though a half-seen stop sequence is held back.
        Assert.Equal(stopped.Text, string.Concat(generator.Start("ab", options with { Stop = [stop] }).Pieces));
    }

    [Fact]
    public void ATinyTopP_LeavesOnlyTheLikeliestToken()
    {
        using var model = Small.Untrained();
        var generator = new TextGenerator(model, Bytes);

        var greedy = generator.Tokens(Bytes.Encode("abc"), new GenerationOptions { MaxNewTokens = 20, Temperature = 0 }, default).ToArray();
        var narrow = generator.Tokens(Bytes.Encode("abc"), new GenerationOptions { MaxNewTokens = 20, Temperature = 1.5, TopK = 0, TopP = 1e-9, Seed = 5 }, default).ToArray();

        Assert.Equal(greedy, narrow);
    }

    [Fact]
    public void TokensTheTokenizerNeverDefined_AreNeverWritten()
    {
        // The model has room for 400 tokens but the tokenizer only knows 259 of them.
        using var model = Small.Untrained(config: new ModelConfig { ContextLength = 16, Layers = 1, Heads = 2, EmbeddingSize = 32, VocabSize = 400 });
        var generator = new TextGenerator(model, Bytes);

        var tokens = generator.Tokens([], new GenerationOptions { MaxNewTokens = 300, Temperature = 3.0, TopK = 0, Seed = 2 }, default).ToArray();

        Assert.NotEmpty(tokens);
        Assert.All(tokens, token => Assert.InRange(token, 0, SpecialTokens.ByteCount - 1));
    }

    [Theory]
    [InlineData(0, 0.8, 1.0)]
    [InlineData(5_000, 0.8, 1.0)]
    [InlineData(10, -0.1, 1.0)]
    [InlineData(10, 0.8, 0.0)]
    [InlineData(10, 0.8, 1.5)]
    public void SettingsThatMakeNoSense_AreRefused(int tokens, double temperature, double topP)
    {
        var options = new GenerationOptions { MaxNewTokens = tokens, Temperature = temperature, TopP = topP };

        Assert.ThrowsAny<ArgumentException>(options.Validate);
    }

    /// <summary>Reads every byte as a lower-case letter, so text from an untrained model is plain enough to search.</summary>
    private sealed class LetterTokenizer : ITokenizer
    {
        private static readonly byte[] Letters = [.. Enumerable.Range(0, 256).Select(value => (byte)('a' + value % 26))];

        public TokenizerKind Kind => TokenizerKind.Bytes;
        public int VocabularySize => SpecialTokens.FirstMergedToken;
        public int[] Encode(string text) => [.. text.Select(character => (int)character % 256)];
        public ReadOnlySpan<byte> BytesOf(int token) => token is >= 0 and < 256 ? Letters.AsSpan(token, 1) : [];
        public void Save(string path) => throw new NotSupportedException();
    }
}
