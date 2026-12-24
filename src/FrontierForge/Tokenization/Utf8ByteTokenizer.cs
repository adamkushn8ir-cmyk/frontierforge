using System.Text;
using FrontierForge.Config;

namespace FrontierForge.Tokenization;

/// <summary>One token per byte. Nothing to train, and every language works.</summary>
public sealed class Utf8ByteTokenizer : ITokenizer
{
    private static readonly byte[] Bytes = Enumerable.Range(0, SpecialTokens.ByteCount).Select(value => (byte)value).ToArray();

    public TokenizerKind Kind => TokenizerKind.Bytes;
    public int VocabularySize => SpecialTokens.FirstMergedToken;

    public int[] Encode(string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var tokens = new int[bytes.Length];
        for (var index = 0; index < bytes.Length; index++) tokens[index] = bytes[index];
        return tokens;
    }

    public ReadOnlySpan<byte> BytesOf(int token) =>
        token is >= 0 and < SpecialTokens.ByteCount ? Bytes.AsSpan(token, 1) : [];

    public void Save(string path) => File.WriteAllText(path, """{ "kind": "bytes" }""");
}
