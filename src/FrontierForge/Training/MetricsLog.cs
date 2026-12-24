using System.Text.Json;
using FrontierForge.Config;

namespace FrontierForge.Training;

public sealed record MetricsEntry(
    long Step,
    double TrainingLoss,
    double? ValidationLoss,
    double LearningRate,
    double TokensPerSecond,
    double ElapsedSeconds,
    string? Sample);

/// <summary>One line of JSON per measurement, appended as training runs, so a run can be read while it is still going.</summary>
public sealed class MetricsLog(string path)
{
    public const string FileName = "metrics.jsonl";

    private static readonly JsonSerializerOptions Compact = new(AppConfig.Json) { WriteIndented = false };

    public void Append(MetricsEntry entry) => File.AppendAllText(path, JsonSerializer.Serialize(entry, Compact) + "\n");

    /// <summary>Drops anything logged after <paramref name="step"/>, so a resumed run does not leave two versions of the same steps.</summary>
    public void TruncateAfter(long step)
    {
        if (!File.Exists(path)) return;
        File.WriteAllLines(path, Read(path).Where(entry => entry.Step <= step).Select(entry => JsonSerializer.Serialize(entry, Compact)));
    }

    public static IReadOnlyList<MetricsEntry> Read(string path) =>
        File.Exists(path)
            ? [.. File.ReadLines(path).Where(line => line.Length > 0).Select(line => JsonSerializer.Deserialize<MetricsEntry>(line, Compact)!)]
            : [];
}
