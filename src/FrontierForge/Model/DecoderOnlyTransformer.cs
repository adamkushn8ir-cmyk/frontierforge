using FrontierForge.Config;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using F = TorchSharp.torch.nn.functional;

namespace FrontierForge.Model;

public sealed class DecoderOnlyTransformer : Module<Tensor, Tensor>
{
    private readonly ModelConfig _config;
    private readonly Device _device;
    private readonly Embedding tokenEmbedding;
    private readonly Embedding positionEmbedding;
    private readonly Dropout embeddingDropout;
    private readonly ModuleList<TransformerBlock> blocks;
    private readonly LayerNorm finalNorm;
    private readonly Linear lmHead;

    public DecoderOnlyTransformer(ModelConfig config, Device device) : base(nameof(DecoderOnlyTransformer))
    {
        _config = config;
        _device = device;
        tokenEmbedding = nn.Embedding(config.VocabSize, config.EmbeddingSize, device: device);
        positionEmbedding = nn.Embedding(config.ContextLength, config.EmbeddingSize, device: device);
        embeddingDropout = nn.Dropout(config.Dropout);
        blocks = nn.ModuleList(Enumerable.Range(0, config.Layers).Select(_ => new TransformerBlock(config, device)).ToArray());
        finalNorm = nn.LayerNorm(config.EmbeddingSize, device: device);
        lmHead = nn.Linear(config.EmbeddingSize, config.VocabSize, hasBias: false, device: device);
        if (config.TieEmbeddings) tokenEmbedding.weight = lmHead.weight;
        RegisterComponents();
        apply(InitializeWeights);
    }

    public ModelConfig Config => _config;
    public Device Device => _device;

    private static void InitializeWeights(nn.Module module)
    {
        if (module is Linear linear)
        {
            torch.nn.init.normal_(linear.weight, mean: 0.0, std: 0.02);
            if (linear.bias is not null) torch.nn.init.zeros_(linear.bias);
        }
        else if (module is Embedding embedding)
        {
            torch.nn.init.normal_(embedding.weight, mean: 0.0, std: 0.02);
        }
    }

    public override Tensor forward(Tensor input)
    {
        using var scope = torch.NewDisposeScope();
        var shape = input.size();
        var sequenceLength = shape[1];
        if (sequenceLength > _config.ContextLength)
            throw new ArgumentOutOfRangeException(nameof(input), $"Sequence length {sequenceLength} exceeds context length {_config.ContextLength}.");

        var positions = torch.arange(0, sequenceLength, dtype: ScalarType.Int64, device: _device);
        var x = tokenEmbedding.forward(input) + positionEmbedding.forward(positions);
        x = embeddingDropout.forward(x);
        foreach (var block in blocks) x = block.forward(x);
        x = finalNorm.forward(x);
        var logits = lmHead.forward(x);
        return logits.MoveToOuterDisposeScope();
    }

    public (Tensor Logits, Tensor Loss) ForwardWithLoss(Tensor input, Tensor targets)
    {
        var logits = forward(input);
        var loss = F.cross_entropy(logits.view(-1, _config.VocabSize), targets.view(-1));
        return (logits, loss);
    }
}

public sealed class TransformerBlock : Module<Tensor, Tensor>
{
    private readonly LayerNorm attentionNorm;
    private readonly CausalSelfAttention attention;
    private readonly LayerNorm mlpNorm;
    private readonly FeedForward mlp;

    public TransformerBlock(ModelConfig config, Device device) : base(nameof(TransformerBlock))
    {
        attentionNorm = nn.LayerNorm(config.EmbeddingSize, device: device);
        attention = new CausalSelfAttention(config, device);
        mlpNorm = nn.LayerNorm(config.EmbeddingSize, device: device);
        mlp = new FeedForward(config, device);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var scope = torch.NewDisposeScope();
        var x = input + attention.forward(attentionNorm.forward(input));
        x = x + mlp.forward(mlpNorm.forward(x));
        return x.MoveToOuterDisposeScope();
    }
}

public sealed class CausalSelfAttention : Module<Tensor, Tensor>
{
    private readonly ModelConfig _config;
    private readonly Linear qkvProjection;
    private readonly Linear outputProjection;
    private readonly Dropout outputDropout;

    public CausalSelfAttention(ModelConfig config, Device device) : base(nameof(CausalSelfAttention))
    {
        _config = config;
        qkvProjection = nn.Linear(config.EmbeddingSize, 3L * config.EmbeddingSize, hasBias: false, device: device);
        outputProjection = nn.Linear(config.EmbeddingSize, config.EmbeddingSize, hasBias: false, device: device);
        outputDropout = nn.Dropout(config.Dropout);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var scope = torch.NewDisposeScope();
        var shape = input.size();
        var batch = shape[0];
        var time = shape[1];
        var channels = shape[2];
        var headSize = channels / _config.Heads;

        var qkv = qkvProjection.forward(input);
        var split = qkv.split(channels, dim: 2);
        var query = split[0].view(batch, time, _config.Heads, headSize).transpose(1, 2);
        var key = split[1].view(batch, time, _config.Heads, headSize).transpose(1, 2);
        var value = split[2].view(batch, time, _config.Heads, headSize).transpose(1, 2);
        var attended = F.scaled_dot_product_attention(query, key, value, is_casual: true);
        attended = attended.transpose(1, 2).contiguous().view(batch, time, channels);
        attended = outputDropout.forward(outputProjection.forward(attended));
        return attended.MoveToOuterDisposeScope();
    }
}

public sealed class FeedForward : Module<Tensor, Tensor>
{
    private readonly Linear expand;
    private readonly GELU activation;
    private readonly Linear contract;
    private readonly Dropout dropout;

    public FeedForward(ModelConfig config, Device device) : base(nameof(FeedForward))
    {
        var hidden = (long)config.EmbeddingSize * config.MlpMultiplier;
        expand = nn.Linear(config.EmbeddingSize, hidden, hasBias: false, device: device);
        activation = nn.GELU();
        contract = nn.Linear(hidden, config.EmbeddingSize, hasBias: false, device: device);
        dropout = nn.Dropout(config.Dropout);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var scope = torch.NewDisposeScope();
        var output = dropout.forward(contract.forward(activation.forward(expand.forward(input))));
        return output.MoveToOuterDisposeScope();
    }
}
