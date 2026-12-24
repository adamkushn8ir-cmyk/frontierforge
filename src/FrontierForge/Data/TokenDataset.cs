using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Data;

/// <summary>
/// Serves random stretches of tokens from the prepared shards. Which stretch is served depends only
/// on the seed, the process and the step, so a run that is stopped and resumed sees exactly the
/// text it would have seen anyway.
/// </summary>
public sealed class TokenDataset : IDisposable
{
    private readonly Shard[] _shards;
    private readonly long[] _cumulative;
    private readonly int _seed;
    private readonly int _rank;

    public TokenDataset(string shardDirectory, string prefix, int seed, int rank = 0)
    {
        _seed = seed;
        _rank = rank;
        _shards = [.. Directory.EnumerateFiles(shardDirectory, $"{prefix}-*.bin")
            .OrderBy(path => path, StringComparer.Ordinal)
            .Select(path => new Shard(path))
            .Where(shard => shard.TokenCount > 2)];
        _cumulative = new long[_shards.Length];
        long total = 0;
        for (var index = 0; index < _shards.Length; index++) _cumulative[index] = total += _shards[index].TokenCount;
        TotalTokens = total;
    }

    public long TotalTokens { get; }
    public bool IsEmpty => _shards.Length == 0;

    /// <summary>The longest stretch every shard can serve, less the one extra token used as the answer.</summary>
    public int LongestSequence => IsEmpty ? 0 : (int)Math.Min(int.MaxValue, _shards.Min(shard => shard.TokenCount) - 1);

    public (Tensor Inputs, Tensor Targets) Batch(long step, int batchSize, int sequenceLength, Device device)
    {
        if (IsEmpty) throw new InvalidOperationException("There is no data to read. Run the prepare command first.");
        var inputs = new long[batchSize * sequenceLength];
        var targets = new long[batchSize * sequenceLength];
        var sample = new int[sequenceLength + 1];
        var random = new Random(Mix(_seed, _rank, step));

        for (var row = 0; row < batchSize; row++)
        {
            // Shards are picked by size, so every token is equally likely whichever shard it sits in.
            var position = random.NextInt64(TotalTokens);
            var shard = _shards[ShardHolding(position)];
            shard.Read(sample, random);
            for (var index = 0; index < sequenceLength; index++)
            {
                inputs[row * sequenceLength + index] = sample[index];
                targets[row * sequenceLength + index] = sample[index + 1];
            }
        }

        return (
            torch.tensor(inputs, dtype: ScalarType.Int64, device: device).view(batchSize, sequenceLength),
            torch.tensor(targets, dtype: ScalarType.Int64, device: device).view(batchSize, sequenceLength));
    }

    private int ShardHolding(long position)
    {
        var index = Array.BinarySearch(_cumulative, position + 1);
        return Math.Min(_shards.Length - 1, index >= 0 ? index : ~index);
    }

    private static int Mix(int seed, int rank, long step)
    {
        // SplitMix64: neighbouring steps give unrelated streams.
        var value = unchecked((ulong)seed * 0x9E3779B97F4A7C15UL + (ulong)rank * 0xBF58476D1CE4E5B9UL + (ulong)step * 0x94D049BB133111EBUL);
        value = unchecked((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL);
        value = unchecked((value ^ (value >> 27)) * 0x94D049BB133111EBUL);
        return (int)((value ^ (value >> 31)) & 0x7FFFFFFF);
    }

    public void Dispose()
    {
        foreach (var shard in _shards) shard.Dispose();
    }

    private sealed class Shard : IDisposable
    {
        private readonly Microsoft.Win32.SafeHandles.SafeFileHandle _handle;

        public Shard(string path)
        {
            _handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess);
            var length = RandomAccess.GetLength(_handle);
            if (length % sizeof(int) != 0) throw new InvalidDataException($"'{path}' is not a token file.");
            TokenCount = length / sizeof(int);
        }

        public long TokenCount { get; }

        public void Read(int[] destination, Random random)
        {
            var lastStart = TokenCount - destination.Length;
            if (lastStart < 0) throw new InvalidOperationException($"A shard holds {TokenCount:N0} tokens, fewer than the {destination.Length:N0} one training example needs. Add more text or lower contextLength.");
            var start = lastStart == 0 ? 0 : random.NextInt64(lastStart + 1);
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(destination.AsSpan());
            var read = 0;
            while (read < bytes.Length)
            {
                var count = RandomAccess.Read(_handle, bytes[read..], start * sizeof(int) + read);
                if (count == 0) throw new EndOfStreamException();
                read += count;
            }
        }

        public void Dispose() => _handle.Dispose();
    }
}
