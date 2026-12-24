using FrontierForge.Tokenization;

namespace FrontierForge.Tests;

public sealed class TokenizerTests
{
    private static readonly string[] Corpus = [.. Enumerable.Repeat(Small.Text, 50)];

    public static TheoryData<string> AwkwardText => new()
    {
        "Once upon a time",
        "naïve café, 東京, 🎾",
        "",
        "   leading and trailing   ",
        "line one\n\nline three\ttabbed",
        "the cat sat on the mat",
        "it's 3.14 — isn't it?",
    };

    [Theory]
    [MemberData(nameof(AwkwardText))]
    public void BothTokenizers_GiveBackExactlyWhatTheyWereGiven(string text)
    {
        foreach (var tokenizer in new ITokenizer[] { new Utf8ByteTokenizer(), BpeTrainer.Train(Corpus, 300) })
        {
            Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
        }
    }

    [Fact]
    public void ALearnedTokenizer_TurnsACommonWordIntoOneToken()
    {
        var tokenizer = BpeTrainer.Train(Corpus, 300);

        Assert.Single(tokenizer.Encode(" the"));
        Assert.Single(tokenizer.Encode(" sat"));
        // A word it never saw still works, as several pieces.
        Assert.True(tokenizer.Encode(" zebra").Length > 1);
        Assert.True(tokenizer.Encode(Small.Text).Length < Small.Text.Length / 2);
    }

    [Fact]
    public void LearningATokenizer_GivesTheSameResultEveryTime()
    {
        var first = BpeTrainer.Train(Corpus, 300);
        var second = BpeTrainer.Train(Corpus, 300);

        Assert.Equal(first.Merges, second.Merges);
    }

    [Fact]
    public void ALearnedTokenizer_StopsAtTheSizeItWasGiven_OrWhenNothingRepeats()
    {
        Assert.Equal(270, BpeTrainer.Train(Corpus, 270).VocabularySize);

        // "ab" can be glued once. After that no pair appears twice.
        var exhausted = BpeTrainer.Train(["ab ab"], 5_000);
        Assert.True(exhausted.VocabularySize < 265, $"It kept learning to {exhausted.VocabularySize} tokens.");
    }

    [Fact]
    public void ASavedTokenizer_ReadsTextTheSameWayOnceLoaded()
    {
        using var folder = new TemporaryFolder();
        var original = BpeTrainer.Train(Corpus, 300);
        var path = Path.Combine(folder.Path, TokenizerFile.FileName);
        original.Save(path);

        var loaded = TokenizerFile.Load(path);

        Assert.Equal(original.VocabularySize, loaded.VocabularySize);
        Assert.Equal(original.Encode("the cat sat on a zebra 🎾"), loaded.Encode("the cat sat on a zebra 🎾"));
    }

    [Fact]
    public void ATokenizerFileThatRefersToATokenThatDoesNotExist_IsRefused()
    {
        using var folder = new TemporaryFolder();
        var path = folder.File(TokenizerFile.FileName, """{ "kind": "bpe", "merges": [[97, 4000]] }""");

        Assert.Throws<InvalidDataException>(() => TokenizerFile.Load(path));
    }

    [Fact]
    public void ACharacterSplitAcrossTokens_IsHeldBackUntilItIsWhole()
    {
        var tokenizer = new Utf8ByteTokenizer();
        var decoder = new StreamingDecoder(tokenizer);
        var tokens = tokenizer.Encode("🎾");

        var pieces = tokens.Select(decoder.Append).ToArray();

        Assert.Equal(4, tokens.Length);
        Assert.Equal(["", "", "", "🎾"], pieces);
    }
}
