using System.Text.Json;
using FrontierForge.Config;
using FrontierForge.Tokenization;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Model;

/// <summary>
/// A trained model as one folder: the weights, the settings that shape them, and the tokenizer that
/// made its data. Anything that loads a model needs only this folder.
/// </summary>
public sealed record ModelBundle(DecoderOnlyTransformer Model, ITokenizer Tokenizer, AppConfig Config, BundleInfo Info, string Directory) : IDisposable
{
    public const string WeightsFile = "model.dat";
    public const string ConfigFile = "config.json";
    public const string InfoFile = "info.json";
    public const string OptimizerFile = "optimizer.dat";
    public const string BestPointer = "best.json";
    public const string LatestPointer = "latest.json";

    public static void Save(string directory, DecoderOnlyTransformer model, ITokenizer tokenizer, AppConfig config, BundleInfo info)
    {
        System.IO.Directory.CreateDirectory(directory);
        model.save(Path.Combine(directory, WeightsFile));
        tokenizer.Save(Path.Combine(directory, TokenizerFile.FileName));
        config.Save(Path.Combine(directory, ConfigFile));
        File.WriteAllText(Path.Combine(directory, InfoFile), JsonSerializer.Serialize(info, AppConfig.Json));
    }

    public static ModelBundle Load(string path, Device device)
    {
        var directory = Resolve(path);
        var config = AppConfig.Load(Path.Combine(directory, ConfigFile));
        var tokenizer = TokenizerFile.Load(Path.Combine(directory, TokenizerFile.FileName));
        var info = JsonSerializer.Deserialize<BundleInfo>(File.ReadAllText(Path.Combine(directory, InfoFile)), AppConfig.Json)
            ?? throw new InvalidDataException("The model's info file is empty.");
        var model = new DecoderOnlyTransformer(config.Model, device);
        model.load(Path.Combine(directory, WeightsFile));
        model.eval();
        return new ModelBundle(model, tokenizer, config, info, directory);
    }

    /// <summary>
    /// Accepts a model folder, or a run folder holding several. From a run folder, writing uses the
    /// checkpoint that scored best on held-back text, and carrying on with training uses the newest.
    /// </summary>
    public static string Resolve(string path, bool newest = false)
    {
        if (File.Exists(Path.Combine(path, WeightsFile))) return path;
        string[] pointers = newest ? [LatestPointer, BestPointer] : [BestPointer, LatestPointer];
        foreach (var pointer in pointers)
        {
            var file = Path.Combine(path, pointer);
            if (!File.Exists(file)) continue;
            var target = JsonSerializer.Deserialize<CheckpointPointer>(File.ReadAllText(file), AppConfig.Json);
            var directory = Path.Combine(path, target!.Directory);
            if (File.Exists(Path.Combine(directory, WeightsFile))) return directory;
        }
        throw new DirectoryNotFoundException($"No trained model was found in '{path}'.");
    }

    public void Dispose() => Model.Dispose();
}

public sealed record BundleInfo(long Step, double TrainingLoss, double? ValidationLoss, long Parameters, DateTimeOffset SavedUtc);

public sealed record CheckpointPointer(long Step, string Directory, double? ValidationLoss);
