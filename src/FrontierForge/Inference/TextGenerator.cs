using FrontierForge.Model;
using FrontierForge.Tokenization;
using TorchSharp;
using static TorchSharp.torch;
using F = TorchSharp.torch.nn.functional;

namespace FrontierForge.Inference;

public sealed class TextGenerator
{
    private readonly Utf8ByteTokenizer _tokenizer = new();

    public string Generate(DecoderOnlyTransformer model, string prompt, int maximumNewTokens, double temperature, int topK)
    {
        if (maximumNewTokens < 1) throw new ArgumentOutOfRangeException(nameof(maximumNewTokens));
        if (temperature <= 0) throw new ArgumentOutOfRangeException(nameof(temperature));
        if (topK < 0) throw new ArgumentOutOfRangeException(nameof(topK));
        var initial = _tokenizer.Encode(prompt, addBos: true);
        var sequence = torch.tensor(initial, dtype: ScalarType.Int64, device: model.Device).unsqueeze(0);
        model.eval();
        using var noGrad = torch.no_grad();

        for (var i = 0; i < maximumNewTokens; i++)
        {
            using var scope = torch.NewDisposeScope();
            var start = Math.Max(0, sequence.size(1) - model.Config.ContextLength);
            var conditioned = sequence.narrow(1, start, sequence.size(1) - start);
            var logits = model.forward(conditioned);
            logits = logits.select(1, logits.size(1) - 1) / temperature;
            if (topK > 0 && topK < model.Config.VocabSize)
            {
                var (values, indices) = torch.topk(logits, topK, dim: -1);
                var probabilities = F.softmax(values, dim: -1);
                var choice = torch.multinomial(probabilities, 1);
                var next = torch.gather(indices, -1, choice);
                var updated = torch.cat([sequence, next], dim: 1).MoveToOuterDisposeScope();
                sequence.Dispose();
                sequence = updated;
            }
            else
            {
                var probabilities = F.softmax(logits, dim: -1);
                var next = torch.multinomial(probabilities, 1);
                var updated = torch.cat([sequence, next], dim: 1).MoveToOuterDisposeScope();
                sequence.Dispose();
                sequence = updated;
            }
        }

        long[] output;
        using (var finalScope = torch.NewDisposeScope())
            output = sequence[0].cpu().contiguous().data<long>().ToArray();
        sequence.Dispose();
        return _tokenizer.Decode(output);
    }
}
