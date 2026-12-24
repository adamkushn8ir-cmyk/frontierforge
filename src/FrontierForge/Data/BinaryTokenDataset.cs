using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Data;

public sealed class BinaryTokenDataset : IDisposable
{
    private readonly ShardHandle[] _shards;
    private readonly Random _random;
    private readonly int _rank;

    public BinaryTokenDataset(string shardDirectory, int seed, int rank)
    {
        _rank = rank;
        var files = Directory.EnumerateFiles(shardDirectory, "shard-*.bin").OrderBy(x => x).ToArray();
        if (files.Length == 0) throw new InvalidOperationException($"No shard files found in '{shardDirectory}'. Run the prepare command first.");
        _shards = files.Select(x => new ShardHandle(x)).Where(x => x.TokenCount > 2).ToArray();
        if (_shards.Length == 0) throw new InvalidOperationException("The shard directory contains no shard with enough tokens for training.");
        _random = new Random(unchecked(seed + rank * 104729));
    }

    public (Tensor Inputs, Tensor Targets) NextBatch(int batchSize, int sequenceLength, Device device)
    {
        var x = new long[batchSize * sequenceLength];
        var y = new long[batchSize * sequenceLength];
        var sample = new int[sequenceLength + 1];

        for (var b = 0; b < batchSize; b++)
        {
            var shard = _shards[(_random.Next(_shards.Length) + _rank) % _shards.Length];
            shard.ReadRandomSequence(sample, _random);
            for (var t = 0; t < sequenceLength; t++)
            {
                x[b * sequenceLength + t] = sample[t];
                y[b * sequenceLength + t] = sample[t + 1];
            }
        }

        var inputs = torch.tensor(x, dtype: ScalarType.Int64, device: device).view(batchSize, sequenceLength);
        var targets = torch.tensor(y, dtype: ScalarType.Int64, device: device).view(batchSize, sequenceLength);
        return (inputs, targets);
    }

    public void Dispose()
    {
        foreach (var shard in _shards) shard.Dispose();
    }

    private sealed class ShardHandle : IDisposable
    {
        private readonly FileStream _stream;
        private readonly object _gate = new();
        public long TokenCount { get; }

        public ShardHandle(string path)
        {
            _stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.RandomAccess);
            if (_stream.Length % sizeof(int) != 0) throw new InvalidDataException($"Shard '{path}' is not an Int32 token file.");
            TokenCount = _stream.Length / sizeof(int);
        }

        public void ReadRandomSequence(int[] destination, Random random)
        {
            var maximumStart = TokenCount - destination.Length;
            if (maximumStart < 0) throw new InvalidOperationException("Shard is shorter than the requested sequence.");
            var start = maximumStart == 0 ? 0 : random.NextInt64(maximumStart + 1);
            var bytes = new byte[destination.Length * sizeof(int)];
            lock (_gate)
            {
                _stream.Position = start * sizeof(int);
                _stream.ReadExactly(bytes);
            }
            Buffer.BlockCopy(bytes, 0, destination, 0, bytes.Length);
        }

        public void Dispose() => _stream.Dispose();
    }
}
