using System.Collections.Concurrent;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using FrontierForge.Config;

namespace FrontierForge.Tokenization;

/// <summary>
/// Byte-pair encoding: start from bytes and keep gluing the most common neighbouring pair into a new
/// token. Common words end up as one token, rare ones as a few pieces, and nothing is ever unknown.
/// </summary>
public sealed partial class BpeTokenizer : ITokenizer
{
    private const int MaximumCachedPieces = 200_000;

    private readonly (int Left, int Right)[] _merges;
    private readonly Dictionary<long, int> _rank = [];
    private readonly byte[][] _bytes;
    private readonly ConcurrentDictionary<string, int[]> _cache = new(StringComparer.Ordinal);

    public BpeTokenizer(IReadOnlyList<(int Left, int Right)> merges)
    {
        _merges = [.. merges];
        _bytes = new byte[SpecialTokens.FirstMergedToken + _merges.Length][];
        for (var value = 0; value < SpecialTokens.ByteCount; value++) _bytes[value] = [(byte)value];
        for (var special = SpecialTokens.ByteCount; special < SpecialTokens.FirstMergedToken; special++) _bytes[special] = [];

        for (var index = 0; index < _merges.Length; index++)
        {
            var (left, right) = _merges[index];
            var token = SpecialTokens.FirstMergedToken + index;
            if (left < 0 || right < 0 || left >= token || right >= token)
                throw new InvalidDataException($"Merge {index} refers to a token that does not exist yet.");
            _bytes[token] = [.. _bytes[left], .. _bytes[right]];
            _rank[Key(left, right)] = index;
        }
    }

    public TokenizerKind Kind => TokenizerKind.Bpe;
    public int VocabularySize => _bytes.Length;
    public IReadOnlyList<(int Left, int Right)> Merges => _merges;

    /// <summary>
    /// Text is cut into words (each keeping the space in front of it), numbers, punctuation and runs
    /// of whitespace. Pairs are only glued inside a piece, so a token never straddles two words.
    /// </summary>
    [GeneratedRegex(@" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+")]
    internal static partial Regex Pieces();

    public int[] Encode(string text)
    {
        var tokens = new List<int>(text.Length / 3 + 4);
        foreach (var match in Pieces().EnumerateMatches(text))
        {
            var piece = text.Substring(match.Index, match.Length);
            if (!_cache.TryGetValue(piece, out var encoded))
            {
                encoded = EncodePiece(piece);
                if (_cache.Count < MaximumCachedPieces) _cache[piece] = encoded;
            }
            tokens.AddRange(encoded);
        }
        return [.. tokens];
    }

    private int[] EncodePiece(string piece)
    {
        var symbols = new List<int>(Encoding.UTF8.GetByteCount(piece));
        foreach (var value in Encoding.UTF8.GetBytes(piece)) symbols.Add(value);

        // Apply merges in the order they were learned: the earliest-learned pair present goes first.
        while (symbols.Count > 1)
        {
            var best = int.MaxValue;
            for (var index = 0; index < symbols.Count - 1; index++)
            {
                if (_rank.TryGetValue(Key(symbols[index], symbols[index + 1]), out var rank) && rank < best) best = rank;
            }
            if (best == int.MaxValue) break;

            var (left, right) = _merges[best];
            var merged = SpecialTokens.FirstMergedToken + best;
            var write = 0;
            for (var read = 0; read < symbols.Count; read++)
            {
                if (read < symbols.Count - 1 && symbols[read] == left && symbols[read + 1] == right)
                {
                    symbols[write++] = merged;
                    read++;
                }
                else
                {
                    symbols[write++] = symbols[read];
                }
            }
            symbols.RemoveRange(write, symbols.Count - write);
        }
        return [.. symbols];
    }

    public ReadOnlySpan<byte> BytesOf(int token) => token >= 0 && token < _bytes.Length ? _bytes[token] : [];

    public void Save(string path)
    {
        using var stream = File.Create(path);
        using var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = false });
        writer.WriteStartObject();
        writer.WriteString("kind", "bpe");
        writer.WriteNumber("version", 1);
        writer.WriteStartArray("merges");
        foreach (var (left, right) in _merges)
        {
            writer.WriteStartArray();
            writer.WriteNumberValue(left);
            writer.WriteNumberValue(right);
            writer.WriteEndArray();
        }
        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    internal static BpeTokenizer FromJson(JsonElement root)
    {
        var merges = new List<(int, int)>();
        foreach (var pair in root.GetProperty("merges").EnumerateArray()) merges.Add((pair[0].GetInt32(), pair[1].GetInt32()));
        return new BpeTokenizer(merges);
    }

    internal static long Key(int left, int right) => ((long)left << 32) | (uint)right;
}
