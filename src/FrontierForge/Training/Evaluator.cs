using FrontierForge.Data;
using FrontierForge.Model;
using TorchSharp;

namespace FrontierForge.Training;

public static class Evaluator
{
    /// <summary>The average error over a fixed set of batches, so two scores of the same data are comparable.</summary>
    public static double Loss(DecoderOnlyTransformer model, TokenDataset dataset, int batches, int batchSize)
    {
        model.eval();
        using var noGradients = torch.no_grad();
        double total = 0;
        for (var batch = 0; batch < batches; batch++)
        {
            using var scope = torch.NewDisposeScope();
            var (inputs, targets) = dataset.Batch(batch, batchSize, model.Config.ContextLength, model.Device);
            total += model.ForwardWithLoss(inputs, targets).Loss.item<float>();
        }
        return total / batches;
    }

    /// <summary>The average error over a whole text, read once from start to end.</summary>
    public static TextScore Score(DecoderOnlyTransformer model, IReadOnlyList<int> tokens, long bytes)
    {
        var context = model.Config.ContextLength;
        if (tokens.Count < 2) throw new InvalidOperationException("The text is too short to score.");
        model.eval();
        using var noGradients = torch.no_grad();
        double total = 0;
        long predicted = 0;

        for (var start = 0; start < tokens.Count - 1; start += context)
        {
            using var scope = torch.NewDisposeScope();
            var length = Math.Min(context, tokens.Count - 1 - start);
            var inputs = new long[length];
            var targets = new long[length];
            for (var index = 0; index < length; index++)
            {
                inputs[index] = tokens[start + index];
                targets[index] = tokens[start + index + 1];
            }
            using var x = torch.tensor(inputs, device: model.Device).view(1, length);
            using var y = torch.tensor(targets, device: model.Device).view(1, length);
            total += model.ForwardWithLoss(x, y).Loss.item<float>() * length;
            predicted += length;
        }

        var loss = total / predicted;
        return new TextScore(loss, Math.Exp(loss), loss / Math.Log(2) * predicted / Math.Max(1, bytes), predicted);
    }
}

/// <param name="BitsPerByte">
/// Error per byte of text. Unlike loss per token, it can be compared between models that cut text
/// into tokens differently.
/// </param>
public sealed record TextScore(double Loss, double Perplexity, double BitsPerByte, long Tokens);
