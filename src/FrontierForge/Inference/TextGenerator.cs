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

    /// <summary>
    /// Yields tokens until the model ends the text or the limit is reached. A prompt that is empty
    /// starts from the end-of-text marker, which in training always comes before a new document.
    /// </summary>
    internal IEnumerable<int> Tokens(IReadOnlyList<int> prompt, GenerationOptions options, CancellationToken cancellation)
    {
        var context = model.Config.ContextLength;
        var history = new List<int>(prompt.Count == 0 ? [SpecialTokens.Eos] : prompt);
        if (history.Count > context) history.RemoveRange(0, history.Count - context);

        model.eval();
        using var banned = BannedTokens();
        var sampler = new Sampler(options, banned);
        using var cache = model.NewCache();
        var pending = history.ToArray();

        for (var written = 0; written < options.MaxNewTokens; written++)
        {
            cancellation.ThrowIfCancellationRequested();
            if (history.Count > context)
            {
                // The context is full. Keep the newer half and work it out afresh: positions have
                // moved, so what was cached about the old ones no longer applies.
                history.RemoveRange(0, history.Count - context / 2);
                cache.Reset();
                pending = [.. history];
            }
            else if (!options.UseCache)
            {
                cache.Reset();
                pending = [.. history];
            }

            int next;
            using (torch.no_grad())
            using (torch.NewDisposeScope())
            {
                using var input = torch.tensor(pending.Select(token => (long)token).ToArray(), device: model.Device).view(1, pending.Length);
                var logits = model.Forward(input, cache);
                next = sampler.Next(logits[0, pending.Length - 1]);
            }

            if (next == SpecialTokens.Eos) yield break;
            history.Add(next);
            pending = [next];
            yield return next;
        }
    }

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

    public IEnumerable<string> Pieces
    {
        get
        {
            var decoder = new StreamingDecoder(_generator.Tokenizer);
            var held = new StringBuilder();
            var endedByModel = true;

            foreach (var token in _generator.Tokens(_prompt, _options, _cancellation))
            {
                CompletionTokens++;
                held.Append(decoder.Append(token));
                var text = held.ToString();

                var stopAt = _options.Stop.Select(stop => text.IndexOf(stop, StringComparison.Ordinal)).Where(index => index >= 0).DefaultIfEmpty(-1).Min();
                if (stopAt >= 0)
                {
                    FinishReason = TextGenerator.FinishedAtStop;
                    if (stopAt > 0) yield return text[..stopAt];
                    yield break;
                }

                // Text that could be the start of a stop sequence waits until the next token settles it.
                var safe = text.Length - LongestStopPrefixAtEnd(text);
                if (safe > 0)
                {
                    yield return text[..safe];
                    held.Remove(0, safe);
                }
                if (CompletionTokens == _options.MaxNewTokens) endedByModel = false;
            }

            if (endedByModel) FinishReason = TextGenerator.FinishedAtStop;
            if (held.Length > 0) yield return held.ToString();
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
