namespace FrontierForge.Inference;

public sealed record GenerationOptions
{
    public const int MaximumTokens = 4096;
    public const int MaximumAlternatives = 20;

    public int MaxNewTokens { get; init; } = 200;

    /// <summary>0 always takes the likeliest token. Higher values take more chances.</summary>
    public double Temperature { get; init; } = 0.8;

    /// <summary>Only the best this-many tokens can be picked. 0 allows all of them.</summary>
    public int TopK { get; init; } = 50;

    /// <summary>Only the likeliest tokens that together make up this share of the probability can be picked.</summary>
    public double TopP { get; init; } = 1.0;

    /// <summary>The same seed, prompt and settings always give the same text.</summary>
    public int? Seed { get; init; }

    /// <summary>Writing ends before any of these would appear.</summary>
    public IReadOnlyList<string> Stop { get; init; } = [];

    /// <summary>
    /// For each token written, also report this many of the tokens the model thought likeliest, with
    /// their probabilities. 0 reports none.
    /// </summary>
    public int Alternatives { get; init; }

    /// <summary>For each token written, also report which earlier tokens the model was looking at.</summary>
    public bool Attention { get; init; }

    /// <summary>Off only to measure what the cache saves.</summary>
    public bool UseCache { get; init; } = true;

    public void Validate()
    {
        if (MaxNewTokens is < 1 or > MaximumTokens) throw new ArgumentOutOfRangeException(nameof(MaxNewTokens), $"max_tokens must be between 1 and {MaximumTokens}.");
        if (Temperature is < 0 or > 5 || double.IsNaN(Temperature)) throw new ArgumentOutOfRangeException(nameof(Temperature), "temperature must be between 0 and 5.");
        if (TopK < 0) throw new ArgumentOutOfRangeException(nameof(TopK), "top_k must be 0 or more.");
        if (TopP is <= 0 or > 1 || double.IsNaN(TopP)) throw new ArgumentOutOfRangeException(nameof(TopP), "top_p must be above 0 and at most 1.");
        if (Alternatives is < 0 or > MaximumAlternatives) throw new ArgumentOutOfRangeException(nameof(Alternatives), $"top_logprobs must be between 0 and {MaximumAlternatives}.");
        if (Stop.Count > 8 || Stop.Any(string.IsNullOrEmpty)) throw new ArgumentException("stop takes up to 8 non-empty strings.", nameof(Stop));
    }
}

public sealed record GenerationResult(string Text, int PromptTokens, int CompletionTokens, string FinishReason);

/// <summary>One token the model wrote, and what it was weighing up when it wrote it.</summary>
/// <param name="Text">The token as text. A token that is only part of a character shows as a placeholder.</param>
/// <param name="Probability">How likely the model thought this token was, before any setting such as temperature was applied.</param>
/// <param name="Alternatives">The tokens the model thought likeliest here, likeliest first. This token is among them unless it was a long shot.</param>
/// <param name="Looked">The earlier tokens the model looked at most, most first. Empty unless attention was asked for.</param>
/// <param name="Position">Where this token sits, counting the prompt's tokens from 0.</param>
public sealed record TokenStep(int Token, string Text, double Probability, IReadOnlyList<TokenAlternative> Alternatives, IReadOnlyList<Look> Looked, int Position);

public sealed record TokenAlternative(int Token, string Text, double Probability);

/// <param name="Position">A token's place, counting the prompt's tokens from 0.</param>
/// <param name="Share">How much of the model's attention it got, from 0 to 1.</param>
public readonly record struct Look(int Position, float Share);

/// <summary>A run of text ready to show, with the tokens that made it.</summary>
public sealed record WrittenPiece(string Text, IReadOnlyList<TokenStep> Steps);
