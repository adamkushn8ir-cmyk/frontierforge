using System.Runtime.InteropServices;
using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Inference;
using FrontierForge.Model;
using FrontierForge.Training;
using FrontierForge.Utilities;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge;

internal static class Program
{
    private static int Main(string[] args)
    {
        try
        {
            if (args.Length == 0 || args[0] is "help" or "--help" or "-h")
            {
                PrintHelp();
                return 0;
            }

            var command = args[0].ToLowerInvariant();
            var options = ParseOptions(args.Skip(1).ToArray());
            return command switch
            {
                "doctor" => Doctor(),
                "prepare" => Prepare(options),
                "estimate" => Estimate(options),
                "train" => Train(options),
                "generate" => Generate(options),
                "serve" => Serve(options),
                _ => throw new ArgumentException($"Unknown command '{command}'.")
            };
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine(exception);
            return 1;
        }
    }

    private static int Doctor()
    {
        Console.WriteLine("FrontierForge setup check");
        Console.WriteLine($"Operating system: {RuntimeInformation.OSDescription}");
        Console.WriteLine($"Computer type: {RuntimeInformation.ProcessArchitecture}");
        Console.WriteLine($".NET: {RuntimeInformation.FrameworkDescription}");
        Console.WriteLine($"TorchSharp: {typeof(torch).Assembly.GetName().Version}");
        Console.WriteLine($"CUDA ready: {torch.cuda.is_available()}");
        Console.WriteLine($"Apple MPS ready: {torch.mps_is_available()}");
        Console.WriteLine($"Automatic device: {ResolveDevice("auto", 0)}");
        Console.WriteLine("Setup looks good.");
        return 0;
    }

    private static int Prepare(IReadOnlyDictionary<string, string> options)
    {
        var config = AppConfig.Load(Required(options, "config"));
        var input = Required(options, "input");
        var output = options.GetValueOrDefault("output", config.Data.ShardDirectory);
        var manifest = CorpusSharder.Build(input, output, config.Data.TokensPerShard, config.Data.Extensions);
        Console.WriteLine($"Prepared {manifest.TotalTokens:N0} tokens in {manifest.Shards.Count} shards.");
        return 0;
    }

    private static int Estimate(IReadOnlyDictionary<string, string> options)
    {
        var config = AppConfig.Load(Required(options, "config"));
        var worldSize = int.TryParse(options.GetValueOrDefault("world-size"), out var parsed) ? parsed : 1;
        var estimate = ScaleEstimator.Estimate(config.Model, config.Training, worldSize);
        Console.WriteLine($"Parameters: {estimate.Parameters:N0}");
        Console.WriteLine($"BF16 weights: {ScaleEstimator.FormatBytes(estimate.Bf16WeightBytes)}");
        Console.WriteLine($"Approx. Adam training state: {ScaleEstimator.FormatBytes(estimate.ApproximateAdamTrainingBytes)}");
        Console.WriteLine($"Global tokens/optimizer step: {estimate.GlobalTokensPerStep:N0}");
        return 0;
    }

    private static int Train(IReadOnlyDictionary<string, string> options)
    {
        var config = AppConfig.Load(Required(options, "config"));
        var cluster = ClusterContext.FromEnvironment();
        cluster.Validate(config.Cluster);
        var device = ResolveDevice(options.GetValueOrDefault("device", config.Training.Device), cluster.LocalRank);
        if (cluster.IsPrimary) Console.WriteLine($"Training on {device}; worldSize={cluster.WorldSize}");
        new Trainer(config, cluster, device).Run();
        return 0;
    }

    private static int Generate(IReadOnlyDictionary<string, string> options)
    {
        var config = AppConfig.Load(Required(options, "config"));
        var checkpoint = Required(options, "checkpoint");
        var prompt = Required(options, "prompt");
        var count = int.TryParse(options.GetValueOrDefault("tokens"), out var parsedCount) ? parsedCount : 200;
        var temperature = double.TryParse(options.GetValueOrDefault("temperature"), out var parsedTemperature) ? parsedTemperature : 0.8;
        var topK = int.TryParse(options.GetValueOrDefault("top-k"), out var parsedTopK) ? parsedTopK : 50;
        var device = ResolveDevice(options.GetValueOrDefault("device", config.Training.Device), 0);
        using var model = new DecoderOnlyTransformer(config.Model, device);
        model.load(checkpoint);
        Console.WriteLine(new TextGenerator().Generate(model, prompt, count, temperature, topK));
        return 0;
    }


    private static int Serve(IReadOnlyDictionary<string, string> options)
    {
        var config = AppConfig.Load(Required(options, "config"));
        var checkpoint = Required(options, "checkpoint");
        var prefix = options.GetValueOrDefault("url", "http://localhost:5050/");
        var device = ResolveDevice(options.GetValueOrDefault("device", config.Training.Device), 0);
        using var model = new DecoderOnlyTransformer(config.Model, device);
        model.load(checkpoint);
        using var cancellation = new CancellationTokenSource();
        Console.CancelKeyPress += (_, eventArgs) =>
        {
            eventArgs.Cancel = true;
            cancellation.Cancel();
        };
        new InferenceServer(model).RunAsync(prefix, cancellation.Token).GetAwaiter().GetResult();
        return 0;
    }

    private static Device ResolveDevice(string requested, int localRank)
    {
        if (requested.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            if (torch.cuda.is_available()) return new Device(DeviceType.CUDA, localRank);
            if (torch.mps_is_available()) return torch.MPS;
            return torch.CPU;
        }
        if (requested.StartsWith("cuda", StringComparison.OrdinalIgnoreCase))
        {
            if (!torch.cuda.is_available()) throw new InvalidOperationException("CUDA was requested but is not available.");
            var pieces = requested.Split(':');
            var index = pieces.Length == 2 && int.TryParse(pieces[1], out var explicitIndex) ? explicitIndex : localRank;
            return new Device(DeviceType.CUDA, index);
        }
        if (requested.Equals("mps", StringComparison.OrdinalIgnoreCase))
        {
            if (!torch.mps_is_available()) throw new InvalidOperationException("Apple MPS was requested but is not available. Try --device cpu.");
            return torch.MPS;
        }
        if (requested.Equals("cpu", StringComparison.OrdinalIgnoreCase)) return torch.CPU;
        throw new ArgumentException($"Unsupported device '{requested}'. Use auto, cpu, mps, or cuda[:index].");
    }

    private static Dictionary<string, string> ParseOptions(string[] args)
    {
        var result = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (var i = 0; i < args.Length; i++)
        {
            if (!args[i].StartsWith("--")) throw new ArgumentException($"Expected an option, found '{args[i]}'.");
            var key = args[i][2..];
            if (i + 1 >= args.Length || args[i + 1].StartsWith("--")) throw new ArgumentException($"Option '--{key}' requires a value.");
            result[key] = args[++i];
        }
        return result;
    }

    private static string Required(IReadOnlyDictionary<string, string> options, string key) =>
        options.TryGetValue(key, out var value) && !string.IsNullOrWhiteSpace(value)
            ? value
            : throw new ArgumentException($"Missing required option '--{key}'.");

    private static void PrintHelp()
    {
        Console.WriteLine("""
FrontierForge - train a decoder-only language model from random initialization in C#.

Commands:
  doctor   Check that .NET and TorchSharp work on this computer.
  prepare  --config <json> --input <raw-directory> [--output <shard-directory>]
  estimate --config <json> [--world-size <n>]
  train    --config <json> [--device auto|cpu|mps|cuda]
  generate --config <json> --checkpoint <model.dat> --prompt <text> [--device auto|cpu|mps|cuda] [--tokens 200] [--temperature 0.8] [--top-k 50]
  serve    --config <json> --checkpoint <model.dat> [--device auto|cpu|mps|cuda] [--url http://localhost:5050/]

Distributed data parallel environment variables:
  WORLD_SIZE, RANK, LOCAL_RANK
""");
    }
}
