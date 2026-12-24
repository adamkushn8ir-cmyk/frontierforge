using System.Text;

namespace FrontierForge.Tokenization;

public sealed class Utf8ByteTokenizer
{
    public const int ByteTokenCount = 256;
    public const int BosToken = 256;
    public const int EosToken = 257;
    public const int PadToken = 258;
    public const int VocabularySize = 259;

    public long[] Encode(string text, bool addBos = false, bool addEos = false)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var extra = (addBos ? 1 : 0) + (addEos ? 1 : 0);
        var tokens = new long[bytes.Length + extra];
        var offset = 0;
        if (addBos) tokens[offset++] = BosToken;
        foreach (var value in bytes) tokens[offset++] = value;
        if (addEos) tokens[offset] = EosToken;
        return tokens;
    }

    public string Decode(IEnumerable<long> tokens)
    {
        var bytes = tokens.Where(t => t is >= 0 and < ByteTokenCount).Select(t => (byte)t).ToArray();
        return Encoding.UTF8.GetString(bytes);
    }
}
