using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Inference;

/// <summary>Picks the next token from the model's scores.</summary>
internal sealed class Sampler(GenerationOptions options, Tensor bannedTokens)
{
    private readonly Random _random = options.Seed is { } seed ? new Random(seed) : new Random();

    /// <param name="logits">One score per token in the vocabulary.</param>
    public int Next(Tensor logits) => Choose(logits).Token;

    /// <summary>
    /// Picks the next token, and reports how likely the model thought it and its rivals were. Those
    /// probabilities are the model's own, at temperature 1 with nothing cut off, so they say what the
    /// model believed and not what the settings then did with it.
    /// </summary>
    public Choice Choose(Tensor logits)
    {
        using var scope = torch.NewDisposeScope();
        logits = logits.index_fill(0, bannedTokens, float.NegativeInfinity);
        var token = Pick(logits);
        if (options.Alternatives == 0) return new Choice(token, double.NaN, []);

        var believed = torch.softmax(logits.to_type(ScalarType.Float32), 0);
        var (values, indices) = torch.topk(believed, Math.Min(options.Alternatives, (int)believed.size(0)));
        var likeliest = values.cpu().data<float>().ToArray();
        var tokens = indices.cpu().data<long>().ToArray();
        var alternatives = new (int Token, double Probability)[tokens.Length];
        for (var index = 0; index < tokens.Length; index++) alternatives[index] = ((int)tokens[index], likeliest[index]);
        return new Choice(token, believed[token].item<float>(), alternatives);
    }

    private int Pick(Tensor logits)
    {
        if (options.Temperature == 0) return (int)logits.argmax().item<long>();

        var vocabulary = (int)logits.size(0);
        var keep = options.TopK > 0 ? Math.Min(options.TopK, vocabulary) : vocabulary;
        var (values, indices) = torch.topk(logits, keep);
        var scores = values.cpu().to_type(ScalarType.Float32).data<float>().ToArray();
        var tokens = indices.cpu().data<long>().ToArray();

        // The scores arrive best first, so the highest is the first one.
        var probabilities = new double[scores.Length];
        double total = 0;
        for (var index = 0; index < scores.Length; index++)
        {
            total += probabilities[index] = Math.Exp((scores[index] - scores[0]) / options.Temperature);
        }

        var count = probabilities.Length;
        if (options.TopP < 1)
        {
            double running = 0;
            for (count = 0; count < probabilities.Length;)
            {
                running += probabilities[count++] / total;
                if (running >= options.TopP) break;
            }
            total = 0;
            for (var index = 0; index < count; index++) total += probabilities[index];
        }

        var target = _random.NextDouble() * total;
        for (var index = 0; index < count; index++)
        {
            target -= probabilities[index];
            if (target <= 0) return (int)tokens[index];
        }
        return (int)tokens[count - 1];
    }
}

/// <param name="Probability">How likely the model thought the token was. Not worked out unless alternatives were asked for.</param>
internal readonly record struct Choice(int Token, double Probability, (int Token, double Probability)[] Alternatives);
