using System.Text;
using FrontierForge.Model;
using FrontierForge.Tokenization;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Inference;

public sealed class TextGenerator(DecoderOnlyTransformer model, ITokenizer tokenizer)
{
    public const string FinishedAtStop = "stop";
    public const string FinishedAtLength = "length";

    public DecoderOnlyTransformer Model => model;
    public ITokenizer Tokenizer => tokenizer;

    public GenerationResult Generate(string prompt, GenerationOptions options, CancellationToken cancellation = default)
    {
        var run = Start(prompt, options, cancellation);
        var text = string.Concat(run.Pieces);
        return new GenerationResult(text, run.PromptTokens, run.CompletionTokens, run.FinishReason);
    }

    /// <summary>Begins writing. The text arrives piece by piece as <see cref="GenerationRun.Pieces"/> is read.</summary>
    public GenerationRun Start(string prompt, GenerationOptions options, CancellationToken cancellation = default)
    {
        options.Validate();
        return new GenerationRun(this, tokenizer.Encode(prompt), options, cancellation);
    }

    /// <summary>The tokens writing starts from: the prompt, or the end-of-text marker when the prompt is empty.</summary>
    internal static IReadOnlyList<int> StartingTokens(IReadOnlyList<int> prompt) => prompt.Count == 0 ? [SpecialTokens.Eos] : prompt;

    /// <summary>A token as text, on its own. A token that is only part of a character comes out as a placeholder.</summary>
    internal string TextOf(int token) => Encoding.UTF8.GetString(tokenizer.BytesOf(token));

    /// <summary>
    /// Yields tokens until the model ends the text or the limit is reached. A prompt that is empty
    /// starts from the end-of-text marker, which in training always comes before a new document.
    /// </summary>
    internal IEnumerable<int> Tokens(IReadOnlyList<int> prompt, GenerationOptions options, CancellationToken cancellation) =>
        Steps(prompt, options, cancellation).Select(step => step.Token);

    /// <summary>How many of the earlier tokens are reported as looked at, for each token written.</summary>
    private const int MostLooks = 12;

    /// <summary>Attention below this share is left out: with it spread over a hundred tokens, most get next to none.</summary>
    private const float SmallestLook = 0.02f;

    internal IEnumerable<TokenStep> Steps(IReadOnlyList<int> prompt, GenerationOptions options, CancellationToken cancellation)
    {
        var context = model.Config.ContextLength;
        var history = new List<int>(StartingTokens(prompt));
        // How many tokens have fallen off the front, so that a place in the context can be turned
        // back into a place in the whole text.
        var dropped = Math.Max(0, history.Count - context);
        if (dropped > 0) history.RemoveRange(0, dropped);

        model.eval();
        using var banned = BannedTokens();
        var sampler = new Sampler(options, banned);
        using var cache = model.NewCache();
        cache.Watching = options.Attention;
        var pending = history.ToArray();

        for (var written = 0; written < options.MaxNewTokens; written++)
        {
            cancellation.ThrowIfCancellationRequested();
            if (history.Count > context)
            {
                // The context is full. Keep the newer half and work it out afresh: positions have
                // moved, so what was cached about the old ones no longer applies.
                var removed = history.Count - context / 2;
                history.RemoveRange(0, removed);
                dropped += removed;
                cache.Reset();
                pending = [.. history];
            }
            else if (!options.UseCache)
            {
                cache.Reset();
                pending = [.. history];
            }

            Choice choice;
            using (torch.no_grad())
            using (torch.NewDisposeScope())
            {
                using var input = torch.tensor(pending.Select(token => (long)token).ToArray(), device: model.Device).view(1, pending.Length);
                var logits = model.Forward(input, cache);
                choice = sampler.Choose(logits[0, pending.Length - 1]);
            }

            if (choice.Token == SpecialTokens.Eos) yield break;
            var looked = options.Attention ? Looks(cache.Looked(), dropped) : [];
            history.Add(choice.Token);
            pending = [choice.Token];
            yield return new TokenStep(
                choice.Token,
                TextOf(choice.Token),
                choice.Probability,
                [.. choice.Alternatives.Select(other => new TokenAlternative(other.Token, TextOf(other.Token), other.Probability))],
                looked,
                dropped + history.Count - 1);
        }
    }

    /// <summary>The few positions that got most of the attention, as places in the whole text, most first.</summary>
    private static Look[] Looks(float[] shares, int dropped) =>
    [
        .. shares
            .Select((share, position) => new Look(dropped + position, share))
            .Where(look => look.Share >= SmallestLook)
            .OrderByDescending(look => look.Share)
            .Take(MostLooks),
    ];

    /// <summary>Tokens the model has no reason to write: markers that never appear in text, and any the tokenizer never defined.</summary>
    private Tensor BannedTokens()
    {
        var banned = new List<long> { SpecialTokens.Bos, SpecialTokens.Pad };
        for (long token = tokenizer.VocabularySize; token < model.Config.VocabSize; token++) banned.Add(token);
        return torch.tensor(banned.ToArray(), device: model.Device);
    }
}

public sealed class GenerationRun
{
    private readonly TextGenerator _generator;
    private readonly int[] _prompt;
    private readonly GenerationOptions _options;
    private readonly CancellationToken _cancellation;

    internal GenerationRun(TextGenerator generator, int[] prompt, GenerationOptions options, CancellationToken cancellation)
    {
        _generator = generator;
        _prompt = prompt;
        _options = options;
        _cancellation = cancellation;
        PromptTokens = prompt.Length;
    }

    public int PromptTokens { get; }
    public int CompletionTokens { get; private set; }
    public string FinishReason { get; private set; } = TextGenerator.FinishedAtLength;

    /// <summary>The prompt's tokens as text, in order. Places in <see cref="TokenStep.Position"/> and <see cref="Look.Position"/> count along these, then on into what is written.</summary>
    public IReadOnlyList<string> PromptPieces => [.. TextGenerator.StartingTokens(_prompt).Select(_generator.TextOf)];

    public IEnumerable<string> Pieces => Written.Select(piece => piece.Text);

    /// <summary>The text as it is written, each run of it with the tokens that made it.</summary>
    public IEnumerable<WrittenPiece> Written
    {
        get
        {
            var decoder = new StreamingDecoder(_generator.Tokenizer);
            var held = new StringBuilder();
            var steps = new List<TokenStep>();
            var endedByModel = true;

            foreach (var step in _generator.Steps(_prompt, _options, _cancellation))
            {
                CompletionTokens++;
                held.Append(decoder.Append(step.Token));
                var text = held.ToString();

                var stopAt = _options.Stop.Select(stop => text.IndexOf(stop, StringComparison.Ordinal)).Where(index => index >= 0).DefaultIfEmpty(-1).Min();
                if (stopAt >= 0)
                {
                    // The token that completed the stop sequence is not part of the answer.
                    FinishReason = TextGenerator.FinishedAtStop;
                    if (stopAt > 0) yield return new WrittenPiece(text[..stopAt], [.. steps]);
                    yield break;
                }
                steps.Add(step);

                // Text that could be the start of a stop sequence waits until the next token settles it.
                var safe = text.Length - LongestStopPrefixAtEnd(text);
                if (safe > 0)
                {
                    yield return new WrittenPiece(text[..safe], [.. steps]);
                    held.Remove(0, safe);
                    steps.Clear();
                }
                if (CompletionTokens == _options.MaxNewTokens) endedByModel = false;
            }

            if (endedByModel) FinishReason = TextGenerator.FinishedAtStop;
            if (held.Length > 0 || steps.Count > 0) yield return new WrittenPiece(held.ToString(), [.. steps]);
        }
    }

    private int LongestStopPrefixAtEnd(string text)
    {
        var longest = 0;
        foreach (var stop in _options.Stop)
        {
            for (var length = Math.Min(stop.Length - 1, text.Length); length > longest; length--)
            {
                if (text.AsSpan(text.Length - length).SequenceEqual(stop.AsSpan(0, length)))
                {
                    longest = length;
                    break;
                }
            }
        }
        return longest;
    }
}
