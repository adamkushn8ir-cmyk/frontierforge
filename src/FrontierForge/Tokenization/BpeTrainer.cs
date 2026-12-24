using System.Text;

namespace FrontierForge.Tokenization;

public static class BpeTrainer
{
    /// <summary>
    /// Learns merges from text until the vocabulary reaches <paramref name="vocabularySize"/> or no
    /// pair is seen at least <paramref name="minimumFrequency"/> times.
    /// </summary>
    public static BpeTokenizer Train(IEnumerable<string> lines, int vocabularySize, int minimumFrequency = 2)
    {
        if (vocabularySize < SpecialTokens.FirstMergedToken)
            throw new ArgumentOutOfRangeException(nameof(vocabularySize), $"A vocabulary needs at least {SpecialTokens.FirstMergedToken} tokens.");

        // Count each distinct piece once. Everything after this works on pieces, not on the text.
        var pieceCounts = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (var line in lines)
        {
            foreach (var match in BpeTokenizer.Pieces().EnumerateMatches(line))
            {
                var piece = line.Substring(match.Index, match.Length);
                pieceCounts[piece] = pieceCounts.GetValueOrDefault(piece) + 1;
            }
        }

        // Ordered so that the same text always gives the same tokenizer.
        var ordered = pieceCounts.OrderBy(pair => pair.Key, StringComparer.Ordinal).ToArray();
        var words = new int[ordered.Length][];
        var counts = new long[ordered.Length];
        var pairCounts = new Dictionary<long, long>();
        var wordsWithPair = new Dictionary<long, HashSet<int>>();

        for (var word = 0; word < ordered.Length; word++)
        {
            words[word] = [.. Encoding.UTF8.GetBytes(ordered[word].Key).Select(value => (int)value)];
            counts[word] = ordered[word].Value;
            AddPairs(word);
        }

        var merges = new List<(int, int)>();
        while (SpecialTokens.FirstMergedToken + merges.Count < vocabularySize)
        {
            long bestKey = -1, bestCount = 0;
            foreach (var (key, count) in pairCounts)
            {
                if (count > bestCount || (count == bestCount && key < bestKey))
                {
                    bestKey = key;
                    bestCount = count;
                }
            }
            if (bestKey < 0 || bestCount < minimumFrequency) break;

            var left = (int)(bestKey >> 32);
            var right = (int)(bestKey & 0xFFFFFFFF);
            var merged = SpecialTokens.FirstMergedToken + merges.Count;
            merges.Add((left, right));

            foreach (var word in wordsWithPair[bestKey].ToArray())
            {
                var symbols = words[word];
                var result = new List<int>(symbols.Length);
                for (var index = 0; index < symbols.Length; index++)
                {
                    if (index < symbols.Length - 1 && symbols[index] == left && symbols[index + 1] == right)
                    {
                        result.Add(merged);
                        index++;
                    }
                    else
                    {
                        result.Add(symbols[index]);
                    }
                }
                if (result.Count == symbols.Length) continue;

                RemovePairs(word);
                words[word] = [.. result];
                AddPairs(word);
            }
            pairCounts.Remove(bestKey);
            wordsWithPair.Remove(bestKey);
        }

        return new BpeTokenizer(merges);

        void AddPairs(int word)
        {
            var symbols = words[word];
            for (var index = 0; index < symbols.Length - 1; index++)
            {
                var key = BpeTokenizer.Key(symbols[index], symbols[index + 1]);
                pairCounts[key] = pairCounts.GetValueOrDefault(key) + counts[word];
                if (!wordsWithPair.TryGetValue(key, out var set)) wordsWithPair[key] = set = [];
                set.Add(word);
            }
        }

        void RemovePairs(int word)
        {
            var symbols = words[word];
            for (var index = 0; index < symbols.Length - 1; index++)
            {
                var key = BpeTokenizer.Key(symbols[index], symbols[index + 1]);
                var remaining = pairCounts[key] - counts[word];
                if (remaining <= 0) pairCounts.Remove(key);
                else pairCounts[key] = remaining;
            }
        }
    }
}
