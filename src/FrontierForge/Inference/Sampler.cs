using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Inference;

/// <summary>Picks the next token from the model's scores.</summary>
internal sealed class Sampler(GenerationOptions options, Tensor bannedTokens)
{
    private readonly Random _random = options.Seed is { } seed ? new Random(seed) : new Random();

    /// <param name="logits">One score per token in the vocabulary.</param>
    public int Next(Tensor logits)
    {
        using var scope = torch.NewDisposeScope();
        logits = logits.index_fill(0, bannedTokens, float.NegativeInfinity);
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
