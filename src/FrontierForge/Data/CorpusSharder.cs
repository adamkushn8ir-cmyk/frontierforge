using System.Text.Json;
using FrontierForge.Tokenization;

namespace FrontierForge.Data;

public static class CorpusSharder
{
    public static ShardManifest Build(string inputDirectory, string outputDirectory, long tokensPerShard, IReadOnlyCollection<string> extensions)
    {
        if (!Directory.Exists(inputDirectory)) throw new DirectoryNotFoundException(inputDirectory);
        Directory.CreateDirectory(outputDirectory);
        foreach (var old in Directory.EnumerateFiles(outputDirectory, "shard-*.bin")) File.Delete(old);

        var tokenizer = new Utf8ByteTokenizer();
        var files = Directory.EnumerateFiles(inputDirectory, "*", SearchOption.AllDirectories)
            .Where(path => extensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase))
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (files.Length == 0) throw new InvalidOperationException("No supported corpus files were found.");

        var shards = new List<ShardInfo>();
        BinaryWriter? writer = null;
        long currentCount = 0;
        long total = 0;
        int shardIndex = -1;

        void OpenShard()
        {
            writer?.Dispose();
            shardIndex++;
            currentCount = 0;
            var name = $"shard-{shardIndex:D5}.bin";
            writer = new BinaryWriter(File.Create(Path.Combine(outputDirectory, name)));
            shards.Add(new ShardInfo(name, 0));
        }

        OpenShard();
        foreach (var file in files)
        {
            using var reader = new StreamReader(file, detectEncodingFromByteOrderMarks: true);
            string? line;
            while ((line = reader.ReadLine()) is not null)
            {
                var tokens = tokenizer.Encode(line + "\n", addEos: true);
                foreach (var token in tokens)
                {
                    if (currentCount >= tokensPerShard) OpenShard();
                    writer!.Write((int)token);
                    currentCount++;
                    total++;
                    shards[^1] = shards[^1] with { TokenCount = currentCount };
                }
            }
        }
        writer?.Dispose();
        if (total == 0)
        {
            foreach (var shard in shards) File.Delete(Path.Combine(outputDirectory, shard.FileName));
            throw new InvalidOperationException("The corpus files contained no readable text tokens.");
        }

        var manifest = new ShardManifest(DateTimeOffset.UtcNow, total, shards, files.Select(Path.GetFullPath).ToArray());
        File.WriteAllText(Path.Combine(outputDirectory, "manifest.json"), JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));
        return manifest;
    }
}

public sealed record ShardInfo(string FileName, long TokenCount);
public sealed record ShardManifest(DateTimeOffset CreatedUtc, long TotalTokens, IReadOnlyList<ShardInfo> Shards, IReadOnlyList<string> SourceFiles);
