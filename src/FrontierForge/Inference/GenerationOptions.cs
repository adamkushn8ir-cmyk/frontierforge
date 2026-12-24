namespace FrontierForge.Inference;

public sealed record GenerationOptions
{
    public const int MaximumTokens = 4096;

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

    /// <summary>Off only to measure what the cache saves.</summary>
    public bool UseCache { get; init; } = true;

    public void Validate()
    {
        if (MaxNewTokens is < 1 or > MaximumTokens) throw new ArgumentOutOfRangeException(nameof(MaxNewTokens), $"max_tokens must be between 1 and {MaximumTokens}.");
        if (Temperature is < 0 or > 5 || double.IsNaN(Temperature)) throw new ArgumentOutOfRangeException(nameof(Temperature), "temperature must be between 0 and 5.");
        if (TopK < 0) throw new ArgumentOutOfRangeException(nameof(TopK), "top_k must be 0 or more.");
        if (TopP is <= 0 or > 1 || double.IsNaN(TopP)) throw new ArgumentOutOfRangeException(nameof(TopP), "top_p must be above 0 and at most 1.");
        if (Stop.Count > 8 || Stop.Any(string.IsNullOrEmpty)) throw new ArgumentException("stop takes up to 8 non-empty strings.", nameof(Stop));
    }
}

public sealed record GenerationResult(string Text, int PromptTokens, int CompletionTokens, string FinishReason);
