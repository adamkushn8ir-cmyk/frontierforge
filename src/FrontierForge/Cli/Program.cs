using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Inference;
using FrontierForge.Model;
using FrontierForge.Reporting;
using FrontierForge.Serving;
using FrontierForge.Tokenization;
using FrontierForge.Training;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Cli;

internal static class Program
{
    private const string Help = """
        FrontierForge trains a language model from nothing, on your own text.

          prepare   --config <json> --input <folder>           Turn text files into training data
          train     --config <json> [--resume <run>] [--from <model>]
          generate  --model <folder> --prompt <text> [--tokens 200] [--temperature 0.8] [--top-k 50] [--top-p 1] [--seed <n>]
          evaluate  --model <folder> [--input <file or folder>]  Score the model on text
          serve     --model <folder> [--url http://localhost:5050/] [--api-key <key>]
          report    --run <folder>                               Write a page showing how training went
          bench     --model <folder> [--tokens 200]              Measure writing speed
          estimate  --config <json>                              Size of a model, without building it
          doctor                                                 Check this computer is set up

        Every command also takes --device auto|cpu|mps|cuda.
        """;

    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        try
        {
            if (args.Length == 0 || args[0] is "help" or "--help" or "-h")
            {
                Console.WriteLine(Help);
                return 0;
            }

            var options = new Options(args.AsSpan(1));
            return args[0].ToLowerInvariant() switch
            {
                "doctor" => Doctor(),
                "prepare" => Prepare(options),
                "estimate" => Estimate(options),
                "train" => Train(options),
                "generate" => Generate(options),
                "evaluate" => Evaluate(options),
                "serve" => Serve(options),
                "report" => Report(options),
                "bench" => Bench(options),
                _ => throw new ArgumentException($"Unknown command '{args[0]}'. Run with --help to see the commands."),
            };
        }
        catch (Exception exception) when (exception is ArgumentException or InvalidOperationException or IOException or InvalidDataException or NotSupportedException)
        {
            // These are mistakes in how the tool was used, so the message is enough.
            Console.Error.WriteLine(exception.Message);
            return 1;
        }
    }

    private static int Doctor()
    {
        Console.WriteLine($"Operating system  {RuntimeInformation.OSDescription}");
        Console.WriteLine($"Processor         {RuntimeInformation.ProcessArchitecture}, {Environment.ProcessorCount} cores");
        Console.WriteLine($".NET              {RuntimeInformation.FrameworkDescription}");
        Console.WriteLine($"TorchSharp        {typeof(torch).Assembly.GetName().Version}");
        Console.WriteLine($"CUDA              {(torch.cuda.is_available() ? "ready" : "not available")}");
        Console.WriteLine($"Apple GPU         {(torch.mps_is_available() ? "ready" : "not available")}");
        Console.WriteLine($"Will train on     {ResolveDevice("auto", 0)}");
        return 0;
    }

    private static int Prepare(Options options)
    {
        var config = AppConfig.Load(options.Required("config"));
        var manifest = CorpusPreparer.Prepare(options.Required("input"), config, options.Get("output"));
        Console.WriteLine($"{manifest.SourceFiles.Count:N0} files, {manifest.TotalBytes:N0} bytes");
        Console.WriteLine($"{manifest.TrainingTokens:N0} tokens to train on, {manifest.ValidationTokens:N0} held back for testing");
        Console.WriteLine($"{manifest.Tokenizer.ToString().ToLowerInvariant()} tokenizer, {manifest.VocabularySize:N0} tokens, {manifest.BytesPerToken:F2} bytes of text per token");
        return 0;
    }

    private static int Estimate(Options options)
    {
        var config = AppConfig.Load(options.Required("config"));
        var estimate = ScaleEstimator.Estimate(config.Model, config.Training, options.Int("world-size") ?? 1);
        Console.WriteLine($"Parameters               {estimate.Parameters:N0}");
        Console.WriteLine($"Size of the model        {ScaleEstimator.FormatBytes(estimate.Bf16WeightBytes)}");
        Console.WriteLine($"Memory to train (rough)  {ScaleEstimator.FormatBytes(estimate.ApproximateAdamTrainingBytes)}");
        Console.WriteLine($"Tokens per step          {estimate.GlobalTokensPerStep:N0}");
        return 0;
    }

    private static int Train(Options options)
    {
        var config = AppConfig.Load(options.Required("config"));
        var cluster = ClusterContext.FromEnvironment();
        cluster.Validate(config.Cluster);
        var device = ResolveDevice(options.Get("device") ?? config.Training.Device, cluster.LocalRank);
        var trainer = new Trainer(config, cluster, device);
        if (cluster.IsPrimary)
        {
            var estimate = ScaleEstimator.Estimate(config.Model, config.Training, cluster.WorldSize);
            Console.WriteLine($"{config.Model.Name}: {estimate.Parameters:N0} parameters on {device}" + (cluster.IsDistributed ? $", {cluster.WorldSize} processes" : ""));
        }

        var result = trainer.Run(options.Get("resume"), options.Get("from"));
        if (cluster.IsPrimary)
        {
            Console.WriteLine($"Saved to {result.RunDirectory}");
            Console.WriteLine($"Try it: generate --model {result.RunDirectory} --prompt \"...\"");
        }
        return 0;
    }

    private static int Generate(Options options)
    {
        using var bundle = LoadModel(options);
        var generation = new GenerationOptions
        {
            MaxNewTokens = options.Int("tokens") ?? 200,
            Temperature = options.Double("temperature") ?? 0.8,
            TopK = options.Int("top-k") ?? 50,
            TopP = options.Double("top-p") ?? 1.0,
            Seed = options.Int("seed"),
        };
        var prompt = options.Get("prompt") ?? "";
        Console.Write(prompt);
        foreach (var piece in new TextGenerator(bundle.Model, bundle.Tokenizer).Start(prompt, generation).Pieces) Console.Write(piece);
        Console.WriteLine();
        return 0;
    }

    private static int Evaluate(Options options)
    {
        using var bundle = LoadModel(options);
        var input = options.Get("input");
        if (input is null)
        {
            using var validation = new TokenDataset(bundle.Config.Data.ShardDirectory, CorpusPreparer.ValidationPrefix, bundle.Config.Training.Seed);
            if (validation.IsEmpty || validation.LongestSequence < bundle.Config.Model.ContextLength)
                throw new InvalidOperationException("No held-back text was found. Pass --input with a text file or folder to score.");
            var loss = Evaluator.Loss(bundle.Model, validation, batches: 32, bundle.Config.Training.MicroBatchSize);
            var manifest = CorpusPreparer.LoadManifest(bundle.Config.Data.ShardDirectory);
            PrintScore(new TextScore(loss, Math.Exp(loss), loss / Math.Log(2) / manifest.BytesPerToken, validation.TotalTokens));
            return 0;
        }

        var files = File.Exists(input)
            ? [input]
            : Directory.EnumerateFiles(input, "*", SearchOption.AllDirectories)
                .Where(path => bundle.Config.Data.Extensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase))
                .OrderBy(path => path, StringComparer.Ordinal)
                .ToArray();
        if (files.Length == 0) throw new InvalidOperationException($"No text was found at '{input}'.");
        var text = string.Concat(files.Select(File.ReadAllText));
        PrintScore(Evaluator.Score(bundle.Model, bundle.Tokenizer.Encode(text), Encoding.UTF8.GetByteCount(text)));
        return 0;

        static void PrintScore(TextScore score)
        {
            Console.WriteLine($"Error per token    {score.Loss:F4}");
            Console.WriteLine($"Perplexity         {score.Perplexity:F2}");
            Console.WriteLine($"Bits per byte      {score.BitsPerByte:F3}");
        }
    }

    private static int Serve(Options options)
    {
        using var bundle = LoadModel(options);
        var url = options.Get("url") ?? "http://localhost:5050/";
        using var cancellation = new CancellationTokenSource();
        Console.CancelKeyPress += (_, pressed) =>
        {
            pressed.Cancel = true;
            cancellation.Cancel();
        };

        var key = options.Get("api-key");
        Console.WriteLine($"{bundle.Config.Model.Name} is at {url}");
        Console.WriteLine($"OpenAI-compatible API at {url.TrimEnd('/')}/v1" + (key is null ? ". No API key is set: keep this on your own computer." : ""));
        new OpenAiServer(new TextGenerator(bundle.Model, bundle.Tokenizer), bundle.Config.Model.Name, key).RunAsync(url, cancellation.Token).GetAwaiter().GetResult();
        return 0;
    }

    private static int Report(Options options)
    {
        Console.WriteLine($"Wrote {RunReport.Write(options.Required("run"))}");
        return 0;
    }

    private static int Bench(Options options)
    {
        using var bundle = LoadModel(options);
        var tokens = options.Int("tokens") ?? 200;
        var generator = new TextGenerator(bundle.Model, bundle.Tokenizer);

        double Measure(bool useCache, bool watching = false)
        {
            var settings = new GenerationOptions { MaxNewTokens = tokens, Seed = 1, UseCache = useCache, Alternatives = watching ? 6 : 0, Attention = watching };
            generator.Generate("The", settings with { MaxNewTokens = 8 });
            var clock = Stopwatch.StartNew();
            var written = generator.Start("The", settings).Written.Sum(piece => piece.Steps.Count);
            return written / clock.Elapsed.TotalSeconds;
        }

        var cached = Measure(useCache: true);
        var uncached = Measure(useCache: false);
        var watched = Measure(useCache: true, watching: true);
        Console.WriteLine($"With the cache     {cached:N0} tokens a second");
        Console.WriteLine($"Without it         {uncached:N0} tokens a second");
        Console.WriteLine($"Speed-up           {cached / uncached:F1}x");
        Console.WriteLine($"Being watched      {watched:N0} tokens a second (rivals and attention reported for every token)");
        return 0;
    }

    private static ModelBundle LoadModel(Options options)
    {
        var device = ResolveDevice(options.Get("device") ?? "auto", 0);
        return ModelBundle.Load(options.Required("model"), device);
    }

    private static Device ResolveDevice(string requested, int localRank)
    {
        switch (requested.ToLowerInvariant())
        {
            case "auto":
                if (torch.cuda.is_available()) return new Device(DeviceType.CUDA, localRank);
                return torch.mps_is_available() ? torch.MPS : torch.CPU;
            case "cpu":
                return torch.CPU;
            case "mps":
                return torch.mps_is_available() ? torch.MPS : throw new InvalidOperationException("The Apple GPU was asked for but is not available. Try --device cpu.");
            case var cuda when cuda.StartsWith("cuda", StringComparison.Ordinal):
                if (!torch.cuda.is_available()) throw new InvalidOperationException("CUDA was asked for but is not available. Try --device cpu.");
                var parts = cuda.Split(':');
                return new Device(DeviceType.CUDA, parts.Length == 2 && int.TryParse(parts[1], out var index) ? index : localRank);
            default:
                throw new ArgumentException($"Unknown device '{requested}'. Use auto, cpu, mps or cuda.");
        }
    }

    private sealed class Options
    {
        private readonly Dictionary<string, string> _values = new(StringComparer.OrdinalIgnoreCase);

        public Options(ReadOnlySpan<string> args)
        {
            for (var index = 0; index < args.Length; index++)
            {
                if (!args[index].StartsWith("--", StringComparison.Ordinal)) throw new ArgumentException($"Expected an option starting with --, found '{args[index]}'.");
                if (index + 1 >= args.Length) throw new ArgumentException($"{args[index]} needs a value.");
                _values[args[index][2..]] = args[++index];
            }
        }

        public string? Get(string name) => _values.GetValueOrDefault(name);
        public string Required(string name) => Get(name) is { Length: > 0 } value ? value : throw new ArgumentException($"--{name} is required.");
        public int? Int(string name) => Get(name) is { } value ? int.TryParse(value, out var number) ? number : throw new ArgumentException($"--{name} must be a whole number.") : null;
        public double? Double(string name) => Get(name) is { } value
            ? double.TryParse(value, System.Globalization.CultureInfo.InvariantCulture, out var number) ? number : throw new ArgumentException($"--{name} must be a number.")
            : null;
    }
}
