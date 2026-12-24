using System.Diagnostics;
using System.Text.Json;
using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Inference;
using FrontierForge.Model;
using FrontierForge.Tokenization;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace FrontierForge.Training;

public sealed class Trainer(AppConfig config, ClusterContext cluster, Device device)
{
    private const int CheckpointsKept = 3;

    private readonly TrainingConfig _training = config.Training;

    public string RunDirectory { get; } = Path.Combine(config.Training.CheckpointDirectory, config.Model.Name);

    /// <param name="resumeFrom">A checkpoint of this run to carry on from, exactly where it stopped.</param>
    /// <param name="startFrom">Another trained model to start from, for teaching it new text.</param>
    public TrainingResult Run(string? resumeFrom = null, string? startFrom = null, Action<string>? log = null)
    {
        log ??= Console.WriteLine;
        var tokenizer = TokenizerFile.Load(Path.Combine(config.Data.ShardDirectory, TokenizerFile.FileName));
        if (tokenizer.VocabularySize > config.Model.VocabSize)
            throw new InvalidOperationException($"The prepared data uses {tokenizer.VocabularySize} tokens but model.vocabSize is {config.Model.VocabSize}. Run prepare again with this config.");

        using var training = new TokenDataset(config.Data.ShardDirectory, CorpusPreparer.TrainingPrefix, _training.Seed, cluster.Rank);
        using var validation = new TokenDataset(config.Data.ShardDirectory, CorpusPreparer.ValidationPrefix, _training.Seed);
        if (training.IsEmpty) throw new InvalidOperationException($"No prepared data in '{config.Data.ShardDirectory}'. Run the prepare command first.");
        if (training.LongestSequence < config.Model.ContextLength)
            throw new InvalidOperationException($"There is too little text for a context of {config.Model.ContextLength} tokens. Add more text or lower contextLength.");
        var scoreValidation = !validation.IsEmpty && validation.LongestSequence >= config.Model.ContextLength;

        // Every process must start from identical weights.
        torch.random.manual_seed(_training.Seed);
        using var model = new DecoderOnlyTransformer(config.Model, device);
        using var optimizer = CreateOptimizer(model, out var parameters);

        long firstStep = 0;
        double? bestValidation = null, lastValidation = null;
        if (resumeFrom is not null)
        {
            var directory = ModelBundle.Resolve(resumeFrom, newest: true);
            model.load(Path.Combine(directory, ModelBundle.WeightsFile));
            optimizer.load_state_dict(Path.Combine(directory, ModelBundle.OptimizerFile));
            var info = JsonSerializer.Deserialize<BundleInfo>(File.ReadAllText(Path.Combine(directory, ModelBundle.InfoFile)), AppConfig.Json)!;
            firstStep = info.Step;
            lastValidation = info.ValidationLoss;
            bestValidation = ReadPointer(ModelBundle.BestPointer)?.ValidationLoss;
            if (cluster.IsPrimary) log($"Resuming from step {firstStep:N0}.");
        }
        else if (startFrom is not null)
        {
            model.load(Path.Combine(ModelBundle.Resolve(startFrom), ModelBundle.WeightsFile));
            if (cluster.IsPrimary) log($"Starting from the weights in {startFrom}.");
        }

        model.train();
        // Past the shared starting point, each process gets its own random stream.
        torch.random.manual_seed(unchecked(_training.Seed + cluster.Rank * 104729 + firstStep));

        IGradientReducer reducer = cluster.IsDistributed ? new FileSystemGradientReducer(config.Cluster, cluster) : new NoOpGradientReducer();
        var metrics = new MetricsLog(Path.Combine(RunDirectory, MetricsLog.FileName));
        if (cluster.IsPrimary)
        {
            Directory.CreateDirectory(RunDirectory);
            if (resumeFrom is null) File.Delete(Path.Combine(RunDirectory, MetricsLog.FileName));
            else metrics.TruncateAfter(firstStep);
        }

        var parameterCount = parameters.Sum(parameter => parameter.numel());
        var tokensPerStep = (long)_training.MicroBatchSize * config.Model.ContextLength * _training.GradientAccumulationSteps * cluster.WorldSize;
        var clock = Stopwatch.StartNew();
        var sinceLog = Stopwatch.StartNew();
        double lossSinceLog = 0, lastTrainingLoss = double.NaN, tokensPerSecond = 0;
        var stepsSinceLog = 0;

        for (var step = firstStep; step < _training.Steps; step++)
        {
            var learningRate = LearningRateSchedule.Cosine((int)step, _training.Steps, _training.WarmupSteps, _training.LearningRate, _training.MinLearningRate);
            foreach (var group in optimizer.ParamGroups) group.LearningRate = learningRate;
            optimizer.zero_grad();

            double stepLoss = 0;
            for (var micro = 0; micro < _training.GradientAccumulationSteps; micro++)
            {
                using var scope = torch.NewDisposeScope();
                var (inputs, targets) = training.Batch(step * _training.GradientAccumulationSteps + micro, _training.MicroBatchSize, config.Model.ContextLength, device);
                var (_, loss) = model.ForwardWithLoss(inputs, targets);
                stepLoss += loss.item<float>();
                (loss / _training.GradientAccumulationSteps).backward();
            }

            // Anything these make along the way is freed here, so memory stays flat however long training runs.
            using (torch.NewDisposeScope())
            {
                reducer.Reduce(parameters, (int)step);
                torch.nn.utils.clip_grad_norm_(parameters, _training.GradientClip);
                optimizer.step();
            }

            lossSinceLog += stepLoss / _training.GradientAccumulationSteps;
            stepsSinceLog++;
            if (!cluster.IsPrimary) continue;

            var done = step + 1;
            var last = done == _training.Steps;
            var logging = done % _training.LogEvery == 0 || last;
            var evaluating = done % _training.EvaluationInterval == 0 || last;
            var saving = done % _training.SaveEvery == 0 || last;
            if (!logging && !evaluating && !saving) continue;

            lastTrainingLoss = lossSinceLog / stepsSinceLog;
            tokensPerSecond = stepsSinceLog * tokensPerStep / Math.Max(sinceLog.Elapsed.TotalSeconds, 1e-9);
            string? sample = null;
            double? validationNow = null;
            if (evaluating)
            {
                if (scoreValidation) validationNow = lastValidation = Evaluator.Loss(model, validation, _training.EvaluationBatches, _training.MicroBatchSize);
                if (_training.SampleTokens > 0)
                {
                    sample = new TextGenerator(model, tokenizer).Generate(
                        _training.SamplePrompt,
                        new GenerationOptions { MaxNewTokens = _training.SampleTokens, Temperature = 0.8, TopK = 40, Seed = _training.Seed }).Text;
                    sample = _training.SamplePrompt + sample;
                }
                model.train();
            }

            metrics.Append(new MetricsEntry(done, lastTrainingLoss, validationNow, learningRate, tokensPerSecond, clock.Elapsed.TotalSeconds, sample));
            log($"step {done,6:N0}  loss {lastTrainingLoss:F4}" + (validationNow is { } value ? $"  held-out {value:F4}" : "") + $"  {tokensPerSecond:N0} tokens/s");
            lossSinceLog = 0;
            stepsSinceLog = 0;
            sinceLog.Restart();

            if (!saving) continue;
            var name = $"step-{done:D7}";
            ModelBundle.Save(Path.Combine(RunDirectory, name), model, tokenizer, config, new BundleInfo(done, lastTrainingLoss, lastValidation, parameterCount, DateTimeOffset.UtcNow));
            optimizer.save_state_dict(Path.Combine(RunDirectory, name, ModelBundle.OptimizerFile));
            WritePointer(ModelBundle.LatestPointer, new CheckpointPointer(done, name, lastValidation));
            if (validationNow is { } score && (bestValidation is null || score < bestValidation))
            {
                bestValidation = score;
                WritePointer(ModelBundle.BestPointer, new CheckpointPointer(done, name, score));
            }
            RemoveOldCheckpoints();
        }

        reducer.ConfirmAllAgree(Fingerprint(parameters));
        return new TrainingResult(RunDirectory, _training.Steps, lastTrainingLoss, lastValidation, bestValidation, parameterCount);
    }

    /// <summary>
    /// Weight decay pulls weights towards zero. That suits the big tables, but the handful of scale
    /// values in the normalisation layers are meant to sit near one, so they are left out.
    /// </summary>
    private AdamW CreateOptimizer(DecoderOnlyTransformer model, out Parameter[] parameters)
    {
        parameters = [.. model.parameters().DistinctBy(parameter => parameter.Handle)];
        return torch.optim.AdamW(
            [
                new AdamW.ParamGroup(parameters.Where(parameter => parameter.dim() >= 2), new AdamW.Options { weight_decay = _training.WeightDecay }),
                new AdamW.ParamGroup(parameters.Where(parameter => parameter.dim() < 2), new AdamW.Options { weight_decay = 0 }),
            ],
            lr: _training.LearningRate, beta1: 0.9, beta2: 0.95);
    }

    private static string Fingerprint(IEnumerable<Parameter> parameters)
    {
        using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        foreach (var parameter in parameters)
        {
            using var values = parameter.detach().cpu().to_type(ScalarType.Float32).contiguous();
            hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.data<float>().ToArray().AsSpan()));
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    private CheckpointPointer? ReadPointer(string name)
    {
        var path = Path.Combine(RunDirectory, name);
        return File.Exists(path) ? JsonSerializer.Deserialize<CheckpointPointer>(File.ReadAllText(path), AppConfig.Json) : null;
    }

    private void WritePointer(string name, CheckpointPointer pointer) =>
        File.WriteAllText(Path.Combine(RunDirectory, name), JsonSerializer.Serialize(pointer, AppConfig.Json));

    private void RemoveOldCheckpoints()
    {
        var best = ReadPointer(ModelBundle.BestPointer)?.Directory;
        var old = Directory.EnumerateDirectories(RunDirectory, "step-*")
            .OrderByDescending(path => path, StringComparer.Ordinal)
            .Skip(CheckpointsKept)
            .Where(path => Path.GetFileName(path) != best);
        foreach (var directory in old) Directory.Delete(directory, recursive: true);
    }
}

public sealed record TrainingResult(string RunDirectory, long Steps, double TrainingLoss, double? ValidationLoss, double? BestValidationLoss, long Parameters);
