using System.Diagnostics;
using System.Text.Json;
using FrontierForge.Config;
using FrontierForge.Data;
using FrontierForge.Model;
using TorchSharp;
using static TorchSharp.torch;

namespace FrontierForge.Training;

public sealed class Trainer
{
    private readonly AppConfig _config;
    private readonly ClusterContext _cluster;
    private readonly Device _device;

    public Trainer(AppConfig config, ClusterContext cluster, Device device)
    {
        _config = config;
        _cluster = cluster;
        _device = device;
    }

    public void Run()
    {
        // All data-parallel ranks must begin with identical model parameters.
        torch.random.manual_seed(_config.Training.Seed);
        using var dataset = new BinaryTokenDataset(_config.Data.ShardDirectory, _config.Training.Seed, _cluster.Rank);
        using var model = new DecoderOnlyTransformer(_config.Model, _device);
        if (!string.IsNullOrWhiteSpace(_config.Training.ResumeCheckpoint))
        {
            model.load(_config.Training.ResumeCheckpoint!);
            if (_cluster.IsPrimary) Console.WriteLine($"Loaded checkpoint: {_config.Training.ResumeCheckpoint}");
        }
        model.train();
        // After identical initialization/loading, use a rank-specific RNG stream for stochastic layers.
        torch.random.manual_seed(unchecked(_config.Training.Seed + _cluster.Rank * 104729));

        var parameters = model.parameters().ToArray();
        using var optimizer = torch.optim.AdamW(parameters, lr: _config.Training.LearningRate, beta1: 0.9, beta2: 0.95, weight_decay: _config.Training.WeightDecay);
        IGradientReducer reducer = _cluster.IsDistributed
            ? new FileSystemGradientReducer(_config.Cluster, _cluster)
            : new NoOpGradientReducer();

        Directory.CreateDirectory(_config.Training.CheckpointDirectory);
        var stopwatch = Stopwatch.StartNew();
        long tokensSinceLog = 0;
        double lossSinceLog = 0;

        for (var step = 0; step < _config.Training.Steps; step++)
        {
            var learningRate = LearningRateSchedule.Cosine(step, _config.Training.Steps, _config.Training.WarmupSteps, _config.Training.LearningRate, _config.Training.MinLearningRate);
            foreach (var group in optimizer.ParamGroups) group.LearningRate = learningRate;
            optimizer.zero_grad();
            double stepLoss = 0;

            for (var micro = 0; micro < _config.Training.GradientAccumulationSteps; micro++)
            {
                using var scope = torch.NewDisposeScope();
                var (inputs, targets) = dataset.NextBatch(_config.Training.MicroBatchSize, _config.Model.ContextLength, _device);
                var (_, loss) = model.ForwardWithLoss(inputs, targets);
                stepLoss += loss.item<float>();
                var scaledLoss = loss / _config.Training.GradientAccumulationSteps;
                scaledLoss.backward();
            }

            reducer.Reduce(parameters, step);
            torch.nn.utils.clip_grad_norm_(parameters, _config.Training.GradientClip);
            optimizer.step();
            if (_device.type == DeviceType.CUDA) torch.cuda.synchronize();

            var globalTokens = (long)_config.Training.MicroBatchSize * _config.Model.ContextLength * _config.Training.GradientAccumulationSteps * _cluster.WorldSize;
            tokensSinceLog += globalTokens;
            lossSinceLog += stepLoss / _config.Training.GradientAccumulationSteps;

            if ((step + 1) % _config.Training.LogEvery == 0 && _cluster.IsPrimary)
            {
                var seconds = Math.Max(stopwatch.Elapsed.TotalSeconds, 1e-9);
                Console.WriteLine($"step={step + 1} loss={lossSinceLog / _config.Training.LogEvery:F4} lr={learningRate:E3} tokens/s={tokensSinceLog / seconds:N0}");
                stopwatch.Restart();
                tokensSinceLog = 0;
                lossSinceLog = 0;
            }

            if ((step + 1) % _config.Training.SaveEvery == 0 && _cluster.IsPrimary)
                SaveCheckpoint(model, step + 1);
        }

        if (_cluster.IsPrimary && _config.Training.Steps % _config.Training.SaveEvery != 0)
            SaveCheckpoint(model, _config.Training.Steps);
    }

    private void SaveCheckpoint(DecoderOnlyTransformer model, int step)
    {
        var prefix = Path.Combine(_config.Training.CheckpointDirectory, $"{_config.Model.Name}-step-{step:D10}");
        model.save(prefix + ".dat");
        File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(new { step, savedUtc = DateTimeOffset.UtcNow, model = _config.Model }, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"Saved checkpoint: {prefix}.dat");
    }
}
