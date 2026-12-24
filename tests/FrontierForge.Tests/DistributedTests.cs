using System.Diagnostics;
using FrontierForge.Config;

namespace FrontierForge.Tests;

public sealed class DistributedTests
{
    [Fact]
    public void TwoProcessesTrainingTogether_ShareWhatTheyLearn()
    {
        using var folder = new TemporaryFolder();
        var prepared = Small.Prepared(folder, steps: 4, saveEvery: 4);

        // On its own, and as two processes that average what they learned before every step.
        var alone = Small.Train(prepared);
        var together = new AppConfig
        {
            Model = prepared.Model,
            Tokenizer = prepared.Tokenizer,
            Data = prepared.Data,
            Training = Small.Prepared(folder, steps: 4, saveEvery: 4, run: "together").Training,
            Cluster = new ClusterConfig { Backend = DistributedBackend.FileSystem, SynchronizationDirectory = Path.Combine(folder.Path, "sync"), BarrierTimeoutSeconds = 120 },
        };
        var configFile = Path.Combine(folder.Path, "together.json");
        together.Save(configFile);

        var processes = Enumerable.Range(0, 2).Select(rank => Launch(configFile, rank)).ToArray();
        foreach (var process in processes)
        {
            Assert.True(process.WaitForExit(TimeSpan.FromMinutes(3)), "A training process did not finish.");
            Assert.True(process.ExitCode == 0, process.StandardError.ReadToEnd());
        }

        // Each process writes a fingerprint of its final weights, and refuses to finish if another's differs.
        var fingerprints = Directory.GetFiles(together.Cluster.SynchronizationDirectory, "final-r-*.txt").Select(File.ReadAllText).ToArray();
        Assert.Equal(2, fingerprints.Length);
        Assert.Equal(fingerprints[0], fingerprints[1]);

        var shared = Small.Weights(Path.Combine(together.Training.CheckpointDirectory, "test"));
        var single = Small.Weights(alone.RunDirectory);
        Assert.Equal(single.Length, shared.Length);
        // The second process read different text, so the result must differ from training alone.
        Assert.NotEqual(single, shared);
        Assert.All(shared, weight => Assert.True(float.IsFinite(weight)));
    }

    private static Process Launch(string configFile, int rank)
    {
        var start = new ProcessStartInfo("dotnet")
        {
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            UseShellExecute = false,
        };
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "FrontierForge.dll"));
        foreach (var argument in new[] { "train", "--config", configFile, "--device", "cpu" }) start.ArgumentList.Add(argument);
        start.Environment["WORLD_SIZE"] = "2";
        start.Environment["RANK"] = rank.ToString();
        start.Environment["LOCAL_RANK"] = rank.ToString();
        var process = Process.Start(start)!;
        process.OutputDataReceived += (_, _) => { };
        process.BeginOutputReadLine();
        return process;
    }
}
