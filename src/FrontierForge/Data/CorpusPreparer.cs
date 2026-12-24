using System.Text.Json;
using FrontierForge.Config;
using FrontierForge.Tokenization;

namespace FrontierForge.Data;

/// <summary>
/// Turns a folder of text into training data: learns the tokenizer if one is needed, sets aside the
/// end of every file for testing, and writes the tokens out in shards.
/// </summary>
public static class CorpusPreparer
{
    public const string ManifestFileName = "manifest.json";
    public const string TrainingPrefix = "train";
    public const string ValidationPrefix = "val";

    public static ShardManifest Prepare(string inputDirectory, AppConfig config, string? outputDirectory = null)
    {
        var output = outputDirectory ?? config.Data.ShardDirectory;
        if (!Directory.Exists(inputDirectory)) throw new DirectoryNotFoundException($"Input folder not found: {inputDirectory}");

        var files = Directory.EnumerateFiles(inputDirectory, "*", SearchOption.AllDirectories)
            .Where(path => config.Data.Extensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase))
            .OrderBy(path => path, StringComparer.Ordinal)
            .ToArray();
        if (files.Length == 0)
            throw new InvalidOperationException($"No {string.Join(", ", config.Data.Extensions)} files were found in '{inputDirectory}'.");

        Directory.CreateDirectory(output);
        foreach (var old in Directory.EnumerateFiles(output, "*.bin")) File.Delete(old);

        ITokenizer tokenizer = config.Tokenizer.Kind == TokenizerKind.Bpe
            ? BpeTrainer.Train(files.SelectMany(TrainingLines), config.Model.VocabSize)
            : new Utf8ByteTokenizer();
        tokenizer.Save(Path.Combine(output, TokenizerFile.FileName));

        using var training = new ShardWriter(output, TrainingPrefix, config.Data.TokensPerShard);
        using var validation = new ShardWriter(output, ValidationPrefix, config.Data.TokensPerShard);
        long bytes = 0;

        foreach (var file in files)
        {
            var heldOutFrom = HeldOutFrom(file);
            var number = 0;
            foreach (var line in File.ReadLines(file))
            {
                var text = line + "\n";
                bytes += System.Text.Encoding.UTF8.GetByteCount(text);
                (number++ < heldOutFrom ? training : validation).Write(tokenizer.Encode(text));
            }
            // One end marker per document, so the model learns where a text stops.
            training.Write([SpecialTokens.Eos]);
            if (number > heldOutFrom) validation.Write([SpecialTokens.Eos]);
        }

        if (training.TotalTokens < 2) throw new InvalidOperationException("The input files contained no readable text.");

        var manifest = new ShardManifest(
            DateTimeOffset.UtcNow, tokenizer.Kind, tokenizer.VocabularySize, bytes,
            training.TotalTokens, validation.TotalTokens, training.Finish(), validation.Finish(),
            [.. files.Select(file => Path.GetRelativePath(inputDirectory, file))]);
        File.WriteAllText(Path.Combine(output, ManifestFileName), JsonSerializer.Serialize(manifest, AppConfig.Json));
        return manifest;

        // The model must never train on the lines it will be tested on, including while its tokenizer is learned.
        IEnumerable<string> TrainingLines(string file) => File.ReadLines(file).Take(HeldOutFrom(file));

        int HeldOutFrom(string file)
        {
            var lines = File.ReadLines(file).Count();
            return lines - (int)Math.Floor(lines * config.Data.ValidationFraction);
        }
    }

    public static ShardManifest LoadManifest(string shardDirectory)
    {
        var path = Path.Combine(shardDirectory, ManifestFileName);
        if (!File.Exists(path)) throw new InvalidOperationException($"No prepared data in '{shardDirectory}'. Run the prepare command first.");
        return JsonSerializer.Deserialize<ShardManifest>(File.ReadAllText(path), AppConfig.Json)
            ?? throw new InvalidDataException("The data manifest is empty.");
    }

    private sealed class ShardWriter(string directory, string prefix, long tokensPerShard) : IDisposable
    {
        private readonly List<ShardInfo> _shards = [];
        private BinaryWriter? _writer;
        private long _current;

        public long TotalTokens { get; private set; }

        public void Write(ReadOnlySpan<int> tokens)
        {
            foreach (var token in tokens)
            {
                if (_writer is null || _current >= tokensPerShard) Open();
                _writer!.Write(token);
                _current++;
                TotalTokens++;
            }
        }

        public IReadOnlyList<ShardInfo> Finish()
        {
            Close();
            return _shards;
        }

        private void Open()
        {
            Close();
            var name = $"{prefix}-{_shards.Count:D5}.bin";
            _writer = new BinaryWriter(new FileStream(Path.Combine(directory, name), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20));
            _shards.Add(new ShardInfo(name, 0));
        }

        private void Close()
        {
            if (_writer is null) return;
            _writer.Dispose();
            _writer = null;
            _shards[^1] = _shards[^1] with { TokenCount = _current };
            _current = 0;
        }

        public void Dispose() => Close();
    }
}

public sealed record ShardInfo(string FileName, long TokenCount);

public sealed record ShardManifest(
    DateTimeOffset CreatedUtc,
    TokenizerKind Tokenizer,
    int VocabularySize,
    long TotalBytes,
    long TrainingTokens,
    long ValidationTokens,
    IReadOnlyList<ShardInfo> TrainingShards,
    IReadOnlyList<ShardInfo> ValidationShards,
    IReadOnlyList<string> SourceFiles)
{
    /// <summary>How many bytes of text one token covers on average. Bytes give 1; a learned tokenizer gives more.</summary>
    public double BytesPerToken => TotalBytes / (double)Math.Max(1, TrainingTokens + ValidationTokens);
}
