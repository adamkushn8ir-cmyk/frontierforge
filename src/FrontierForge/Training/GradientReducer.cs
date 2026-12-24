using FrontierForge.Config;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace FrontierForge.Training;

public interface IGradientReducer
{
    /// <summary>Replaces this process's gradients with the average across every process.</summary>
    void Reduce(IReadOnlyList<Parameter> parameters, int step);

    /// <summary>Checks, once training is over, that every process ended with the same weights.</summary>
    void ConfirmAllAgree(string fingerprint);
}

public sealed class NoOpGradientReducer : IGradientReducer
{
    public void Reduce(IReadOnlyList<Parameter> parameters, int step) { }
    public void ConfirmAllAgree(string fingerprint) { }
}

/// <summary>
/// Shares gradients between processes through files in a folder they can all reach. It is slow on
/// purpose: it shows how data-parallel training stays in step without needing a GPU cluster to run.
/// </summary>
public sealed class FileSystemGradientReducer : IGradientReducer
{
    private readonly string _root;
    private readonly ClusterContext _cluster;
    private readonly TimeSpan _timeout;

    public FileSystemGradientReducer(ClusterConfig config, ClusterContext cluster)
    {
        _root = Path.GetFullPath(config.SynchronizationDirectory);
        _cluster = cluster;
        _timeout = TimeSpan.FromSeconds(config.BarrierTimeoutSeconds);
        Directory.CreateDirectory(_root);
    }

    public void Reduce(IReadOnlyList<Parameter> parameters, int step)
    {
        var stepDirectory = Path.Combine(_root, $"step-{step:D10}");
        Directory.CreateDirectory(stepDirectory);
        for (var index = 0; index < parameters.Count; index++)
        {
            var gradient = parameters[index].grad;
            if (gradient is null) continue;
            ReduceTensor(stepDirectory, index, gradient);
        }
        Barrier(stepDirectory, "complete");

        // Do not delete the shared step directory until every rank has left the final barrier.
        // Otherwise a fast primary process can remove marker files while a slower rank is still reading them.
        var releasePath = Path.Combine(stepDirectory, "release");
        if (_cluster.IsPrimary) File.WriteAllText(releasePath, "ok");
        WaitFor(() => File.Exists(releasePath), "step release");

        File.WriteAllText(Path.Combine(stepDirectory, $"departed-r-{_cluster.Rank:D5}"), "ok");
        if (_cluster.IsPrimary)
        {
            WaitFor(
                () => Enumerable.Range(0, _cluster.WorldSize)
                    .All(rank => File.Exists(Path.Combine(stepDirectory, $"departed-r-{rank:D5}"))),
                "all ranks to leave the step");
            try { Directory.Delete(stepDirectory, recursive: true); } catch { /* cleanup is best effort */ }
        }
    }

    public void ConfirmAllAgree(string fingerprint)
    {
        string PathFor(int rank) => Path.Combine(_root, $"final-r-{rank:D5}.txt");
        File.WriteAllText(PathFor(_cluster.Rank) + ".tmp", fingerprint);
        File.Move(PathFor(_cluster.Rank) + ".tmp", PathFor(_cluster.Rank), overwrite: true);
        WaitFor(() => Enumerable.Range(0, _cluster.WorldSize).All(rank => File.Exists(PathFor(rank))), "every process to finish");

        var different = Enumerable.Range(0, _cluster.WorldSize).Where(rank => File.ReadAllText(PathFor(rank)) != fingerprint).ToArray();
        if (different.Length > 0)
            throw new InvalidOperationException($"Process {_cluster.Rank} ended with different weights from process {string.Join(", ", different)}. The processes drifted apart, so this run cannot be trusted.");
    }

    private void ReduceTensor(string stepDirectory, int parameterIndex, Tensor gradient)
    {
        using var scope = torch.NewDisposeScope();
        var local = gradient.detach().cpu().to_type(ScalarType.Float32).contiguous();
        var values = local.data<float>().ToArray();
        var rankPath = Path.Combine(stepDirectory, $"p-{parameterIndex:D6}-r-{_cluster.Rank:D5}.bin");
        WriteFloatsAtomically(rankPath, values);
        WaitFor(() => Enumerable.Range(0, _cluster.WorldSize).All(rank => File.Exists(Path.Combine(stepDirectory, $"p-{parameterIndex:D6}-r-{rank:D5}.bin"))), $"gradient files for parameter {parameterIndex}");

        var averagePath = Path.Combine(stepDirectory, $"p-{parameterIndex:D6}-average.bin");
        if (_cluster.IsPrimary)
        {
            var average = new float[values.Length];
            for (var rank = 0; rank < _cluster.WorldSize; rank++)
            {
                var incoming = ReadFloats(Path.Combine(stepDirectory, $"p-{parameterIndex:D6}-r-{rank:D5}.bin"));
                if (incoming.Length != average.Length) throw new InvalidDataException("Gradient lengths differ between ranks.");
                for (var i = 0; i < average.Length; i++) average[i] += incoming[i] / _cluster.WorldSize;
            }
            WriteFloatsAtomically(averagePath, average);
        }
        WaitFor(() => File.Exists(averagePath), $"averaged gradient for parameter {parameterIndex}");
        var averagedValues = ReadFloats(averagePath);
        var averagedTensor = torch.tensor(averagedValues, dtype: ScalarType.Float32, device: gradient.device).view(gradient.shape).to_type(gradient.dtype);
        gradient.copy_(averagedTensor);
        Barrier(stepDirectory, $"p-{parameterIndex:D6}-applied");
    }

    private void Barrier(string directory, string name)
    {
        var own = Path.Combine(directory, $"{name}-r-{_cluster.Rank:D5}");
        File.WriteAllText(own, "ok");
        WaitFor(() => Enumerable.Range(0, _cluster.WorldSize).All(rank => File.Exists(Path.Combine(directory, $"{name}-r-{rank:D5}"))), name);
    }

    private void WaitFor(Func<bool> condition, string description)
    {
        var deadline = DateTime.UtcNow + _timeout;
        while (!condition())
        {
            if (DateTime.UtcNow >= deadline) throw new TimeoutException($"Timed out waiting for {description}.");
            Thread.Sleep(5);
        }
    }

    private static void WriteFloatsAtomically(string path, float[] values)
    {
        var temporary = path + ".tmp-" + Guid.NewGuid().ToString("N");
        using (var stream = File.Create(temporary))
        using (var writer = new BinaryWriter(stream))
        {
            writer.Write(values.Length);
            foreach (var value in values) writer.Write(value);
        }
        File.Move(temporary, path, overwrite: true);
    }

    private static float[] ReadFloats(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        var length = reader.ReadInt32();
        var values = new float[length];
        for (var i = 0; i < length; i++) values[i] = reader.ReadSingle();
        return values;
    }
}
