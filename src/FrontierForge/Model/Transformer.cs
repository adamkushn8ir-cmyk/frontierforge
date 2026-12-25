using FrontierForge.Config;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using F = TorchSharp.torch.nn.functional;

namespace FrontierForge.Model;

/// <summary>
/// A decoder-only transformer with the parts current open models use: rotary positions, RMS
/// normalisation before each sub-layer, and a gated (SwiGLU) feed-forward layer.
/// </summary>
public sealed class DecoderOnlyTransformer : Module<Tensor, Tensor>
{
    private readonly Embedding tokenEmbedding;
    private readonly Dropout embeddingDropout;
    private readonly ModuleList<TransformerBlock> blocks;
    private readonly RmsNorm finalNorm;
    private readonly Linear lmHead;
    private readonly RotaryPositions _positions;

    public DecoderOnlyTransformer(ModelConfig config, Device device) : base(nameof(DecoderOnlyTransformer))
    {
        config.Validate();
        Config = config;
        Device = device;
        _positions = new RotaryPositions(config.HeadSize, config.ContextLength, device);
        tokenEmbedding = nn.Embedding(config.VocabSize, config.EmbeddingSize, device: device);
        embeddingDropout = nn.Dropout(config.Dropout);
        blocks = nn.ModuleList(Enumerable.Range(0, config.Layers).Select(_ => new TransformerBlock(config, _positions, device)).ToArray());
        finalNorm = new RmsNorm(config.EmbeddingSize, device);
        lmHead = nn.Linear(config.EmbeddingSize, config.VocabSize, hasBias: false, device: device);
        if (config.TieEmbeddings) tokenEmbedding.weight = lmHead.weight;
        RegisterComponents();
        InitialiseWeights();
    }

    public ModelConfig Config { get; }
    public Device Device { get; }

    private void InitialiseWeights()
    {
        using var noGradients = torch.no_grad();
        // Layers that write back into the running total start smaller the deeper the model is, so
        // the total does not grow with depth before any training has happened.
        var residual = 0.02 / Math.Sqrt(2.0 * Config.Layers);
        foreach (var (name, parameter) in named_parameters())
        {
            if (parameter.dim() < 2) continue;
            var writesToResidual = name.EndsWith("outputProjection.weight", StringComparison.Ordinal) || name.EndsWith("contract.weight", StringComparison.Ordinal);
            init.normal_(parameter, mean: 0.0, std: writesToResidual ? residual : 0.02);
        }
    }

    public override Tensor forward(Tensor input) => Forward(input, cache: null);

    /// <summary>
    /// With a cache, <paramref name="input"/> holds only the tokens that are new since the last
    /// call, and the earlier ones are not worked out again.
    /// </summary>
    public Tensor Forward(Tensor input, KeyValueCache? cache)
    {
        using var scope = torch.NewDisposeScope();
        var length = input.size(1);
        var start = cache?.Length ?? 0;
        if (start + length > Config.ContextLength)
            throw new ArgumentOutOfRangeException(nameof(input), $"{start + length} tokens is more than the model's context of {Config.ContextLength}.");

        var x = embeddingDropout.forward(tokenEmbedding.forward(input));
        for (var layer = 0; layer < blocks.Count; layer++) x = blocks[layer].Forward(x, start, cache?.Layer(layer));
        cache?.Advance(length);
        return lmHead.forward(finalNorm.forward(x)).MoveToOuterDisposeScope();
    }

    public (Tensor Logits, Tensor Loss) ForwardWithLoss(Tensor input, Tensor targets)
    {
        var logits = forward(input);
        var loss = F.cross_entropy(logits.view(-1, Config.VocabSize), targets.view(-1));
        return (logits, loss);
    }

    public KeyValueCache NewCache() => new(Config.Layers);
}

public sealed class TransformerBlock : Module<Tensor, Tensor>
{
    private readonly RmsNorm attentionNorm;
    private readonly CausalSelfAttention attention;
    private readonly RmsNorm mlpNorm;
    private readonly GatedFeedForward mlp;

    public TransformerBlock(ModelConfig config, RotaryPositions positions, Device device) : base(nameof(TransformerBlock))
    {
        attentionNorm = new RmsNorm(config.EmbeddingSize, device);
        attention = new CausalSelfAttention(config, positions, device);
        mlpNorm = new RmsNorm(config.EmbeddingSize, device);
        mlp = new GatedFeedForward(config, device);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input) => Forward(input, 0, null);

    public Tensor Forward(Tensor input, long start, KeyValueCache.Entry? cache)
    {
        using var scope = torch.NewDisposeScope();
        var x = input + attention.Forward(attentionNorm.forward(input), start, cache);
        x = x + mlp.forward(mlpNorm.forward(x));
        return x.MoveToOuterDisposeScope();
    }
}

public sealed class CausalSelfAttention : Module<Tensor, Tensor>
{
    private readonly ModelConfig _config;
    private readonly RotaryPositions _positions;
    private readonly Linear qkvProjection;
    private readonly Linear outputProjection;
    private readonly Dropout outputDropout;

    public CausalSelfAttention(ModelConfig config, RotaryPositions positions, Device device) : base(nameof(CausalSelfAttention))
    {
        _config = config;
        _positions = positions;
        qkvProjection = nn.Linear(config.EmbeddingSize, 3L * config.EmbeddingSize, hasBias: false, device: device);
        outputProjection = nn.Linear(config.EmbeddingSize, config.EmbeddingSize, hasBias: false, device: device);
        outputDropout = nn.Dropout(config.Dropout);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input) => Forward(input, 0, null);

    public Tensor Forward(Tensor input, long start, KeyValueCache.Entry? cache)
    {
        using var scope = torch.NewDisposeScope();
        var batch = input.size(0);
        var time = input.size(1);
        var channels = input.size(2);

        var split = qkvProjection.forward(input).split(channels, dim: 2);
        Tensor Heads(Tensor tensor) => tensor.view(batch, time, _config.Heads, _config.HeadSize).transpose(1, 2);
        var query = _positions.Rotate(Heads(split[0]), start);
        var key = _positions.Rotate(Heads(split[1]), start);
        var value = Heads(split[2]);

        Tensor attended;
        if (cache is null || start == 0)
        {
            cache?.Store(key, value);
            // Each position may look at itself and at what came before it, never ahead.
            attended = F.scaled_dot_product_attention(query, key, value, is_casual: time > 1);
        }
        else
        {
            (key, value) = cache.Append(key, value);
            // New positions see all of the past, and each other only looking backwards.
            using var mask = time > 1 ? torch.ones(time, start + time, dtype: ScalarType.Bool, device: input.device).tril(start) : null;
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask: mask);
        }

        if (cache is { Watching: true })
        {
            // Where the newest position looked: a share for itself and for each position before it,
            // averaged over the heads. It can only look back, so no mask is needed.
            var newest = query.narrow(2, time - 1, 1);
            var scores = torch.matmul(newest, key.transpose(2, 3)) / Math.Sqrt(_config.HeadSize);
            var shares = torch.softmax(scores, dim: -1).mean([1L]);
            cache.Looked = shares[0, 0].cpu().to_type(ScalarType.Float32).data<float>().ToArray();
        }

        attended = attended.transpose(1, 2).contiguous().view(batch, time, channels);
        return outputDropout.forward(outputProjection.forward(attended)).MoveToOuterDisposeScope();
    }
}

/// <summary>
/// Positions are encoded by turning each pair of numbers in a query or key through an angle that
/// grows with position. How well two positions match then depends on how far apart they are, not on
/// where they sit, and there is no position table to learn.
/// </summary>
public sealed class RotaryPositions
{
    private readonly Tensor _cos;
    private readonly Tensor _sin;

    public RotaryPositions(int headSize, int contextLength, Device device)
    {
        using var scope = torch.NewDisposeScope();
        var frequencies = torch.pow(10000.0, -torch.arange(0, headSize, 2, dtype: ScalarType.Float32) / headSize);
        var angles = torch.outer(torch.arange(contextLength, dtype: ScalarType.Float32), frequencies);
        _cos = angles.cos().to(device).DetachFromDisposeScope();
        _sin = angles.sin().to(device).DetachFromDisposeScope();
    }

    /// <param name="x">Shaped [batch, heads, time, headSize].</param>
    public Tensor Rotate(Tensor x, long start)
    {
        using var scope = torch.NewDisposeScope();
        var time = x.size(2);
        var cos = _cos.narrow(0, start, time);
        var sin = _sin.narrow(0, start, time);
        var pairs = x.reshape(x.size(0), x.size(1), time, -1, 2);
        var first = pairs.select(-1, 0);
        var second = pairs.select(-1, 1);
        var rotated = torch.stack([first * cos - second * sin, first * sin + second * cos], dim: -1);
        return rotated.reshape(x.shape).MoveToOuterDisposeScope();
    }
}

public sealed class RmsNorm : Module<Tensor, Tensor>
{
    private readonly Parameter weight;

    public RmsNorm(int size, Device device) : base(nameof(RmsNorm))
    {
        weight = nn.Parameter(torch.ones(size, device: device));
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var scope = torch.NewDisposeScope();
        var scale = torch.rsqrt(input.pow(2).mean([-1L], keepdim: true) + 1e-6);
        return (input * scale * weight).MoveToOuterDisposeScope();
    }
}

public sealed class GatedFeedForward : Module<Tensor, Tensor>
{
    private readonly Linear expand;
    private readonly Linear gate;
    private readonly Linear contract;
    private readonly Dropout dropout;

    public GatedFeedForward(ModelConfig config, Device device) : base(nameof(GatedFeedForward))
    {
        expand = nn.Linear(config.EmbeddingSize, config.MlpHiddenSize, hasBias: false, device: device);
        gate = nn.Linear(config.EmbeddingSize, config.MlpHiddenSize, hasBias: false, device: device);
        contract = nn.Linear(config.MlpHiddenSize, config.EmbeddingSize, hasBias: false, device: device);
        dropout = nn.Dropout(config.Dropout);
        RegisterComponents();
    }

    public override Tensor forward(Tensor input)
    {
        using var scope = torch.NewDisposeScope();
        var output = contract.forward(F.silu(expand.forward(input)) * gate.forward(input));
        return dropout.forward(output).MoveToOuterDisposeScope();
    }
}

/// <summary>
/// What each layer worked out about the tokens seen so far. Writing a new token then costs one
/// position of work, not the whole text again.
/// </summary>
public sealed class KeyValueCache(int layers) : IDisposable
{
    private readonly Entry[] _layers = [.. Enumerable.Range(0, layers).Select(_ => new Entry())];

    public long Length { get; private set; }

    /// <summary>
    /// When on, every layer notes where the newest position looked. Off by default, because it is
    /// extra work that only someone watching the model needs.
    /// </summary>
    public bool Watching
    {
        get => _layers[0].Watching;
        set { foreach (var layer in _layers) layer.Watching = value; }
    }

    /// <summary>
    /// How much of its attention the newest position gave to each position so far, itself included,
    /// averaged over every layer and head. Adds up to 1. Empty unless <see cref="Watching"/> is on.
    /// </summary>
    public float[] Looked()
    {
        if (_layers[0].Looked is not { } first) return [];
        var total = new float[first.Length];
        foreach (var layer in _layers)
        {
            var looked = layer.Looked!;
            for (var position = 0; position < total.Length; position++) total[position] += looked[position] / _layers.Length;
        }
        return total;
    }

    internal Entry Layer(int index) => _layers[index];
    internal void Advance(long tokens) => Length += tokens;

    public void Reset()
    {
        foreach (var layer in _layers) layer.Clear();
        Length = 0;
    }

    public void Dispose() => Reset();

    public sealed class Entry
    {
        private Tensor? _keys;
        private Tensor? _values;

        internal bool Watching { get; set; }
        internal float[]? Looked { get; set; }

        internal void Store(Tensor keys, Tensor values)
        {
            Clear();
            _keys = keys.detach().DetachFromDisposeScope();
            _values = values.detach().DetachFromDisposeScope();
        }

        internal (Tensor Keys, Tensor Values) Append(Tensor keys, Tensor values)
        {
            var allKeys = torch.cat([_keys!, keys], dim: 2);
            var allValues = torch.cat([_values!, values], dim: 2);
            Store(allKeys, allValues);
            return (_keys!, _values!);
        }

        internal void Clear()
        {
            _keys?.Dispose();
            _values?.Dispose();
            _keys = _values = null;
            Looked = null;
        }
    }
}
