using System.Text;
using System.Text.Json;
using FrontierForge.Config;

namespace FrontierForge.Tokenization;

/// <summary>Token numbers every tokenizer agrees on, so a model never depends on which one made its data.</summary>
public static class SpecialTokens
{
    public const int ByteCount = 256;
    public const int Bos = 256;
    public const int Eos = 257;
    public const int Pad = 258;
    public const int FirstMergedToken = 259;
}

public interface ITokenizer
{
    TokenizerKind Kind { get; }
    int VocabularySize { get; }
    int[] Encode(string text);

    /// <summary>The bytes one token stands for. Special tokens stand for none.</summary>
    ReadOnlySpan<byte> BytesOf(int token);
    void Save(string path);
}

public static class TokenizerExtensions
{
    public static string Decode(this ITokenizer tokenizer, IEnumerable<int> tokens)
    {
        using var bytes = new MemoryStream();
        foreach (var token in tokens) bytes.Write(tokenizer.BytesOf(token));
        return Encoding.UTF8.GetString(bytes.GetBuffer(), 0, (int)bytes.Length);
    }
}

/// <summary>
/// Turns tokens into text one at a time. A character can be split across tokens, so the bytes of
/// an unfinished one are held back until the rest arrives.
/// </summary>
public sealed class StreamingDecoder(ITokenizer tokenizer)
{
    private readonly Decoder _decoder = Encoding.UTF8.GetDecoder();

    public string Append(int token)
    {
        var bytes = tokenizer.BytesOf(token);
        if (bytes.IsEmpty) return string.Empty;
        var characters = new char[Encoding.UTF8.GetMaxCharCount(bytes.Length)];
        var written = _decoder.GetChars(bytes, characters, flush: false);
        return new string(characters, 0, written);
    }
}

public static class TokenizerFile
{
    public const string FileName = "tokenizer.json";

    public static ITokenizer Load(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException("Tokenizer file not found.", path);
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var kind = document.RootElement.GetProperty("kind").GetString();
        return kind switch
        {
            "bytes" => new Utf8ByteTokenizer(),
            "bpe" => BpeTokenizer.FromJson(document.RootElement),
            _ => throw new InvalidDataException($"Unknown tokenizer kind '{kind}'."),
        };
    }
}
