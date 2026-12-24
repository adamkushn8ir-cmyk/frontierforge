using FrontierForge.Config;

namespace FrontierForge;

public static class ScaleEstimator
{
    /// <summary>Counts the model's parameters from its settings, without building it.</summary>
    public static ScaleEstimate Estimate(ModelConfig model, TrainingConfig training, int worldSize)
    {
        var d = (long)model.EmbeddingSize;
        var hidden = (long)model.MlpHiddenSize;
        var attention = 4L * d * d;
        var feedForward = 3L * d * hidden;
        var norms = 2L * d;
        var embeddings = (long)model.VocabSize * d;
        var output = model.TieEmbeddings ? 0 : (long)model.VocabSize * d;
        var parameters = embeddings + output + model.Layers * (attention + feedForward + norms) + d;

        // Weights, gradients and the optimiser's two running averages, all in 32-bit floats.
        var trainingBytes = parameters * 16.0;
        var tokensPerStep = (long)training.MicroBatchSize * model.ContextLength * training.GradientAccumulationSteps * Math.Max(1, worldSize);
        return new ScaleEstimate(parameters, parameters * 2.0, trainingBytes, tokensPerStep);
    }

    public static string FormatBytes(double bytes)
    {
        string[] units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
        var unit = 0;
        while (bytes >= 1024 && unit < units.Length - 1)
        {
            bytes /= 1024;
            unit++;
        }
        return $"{bytes:N2} {units[unit]}";
    }
}

public sealed record ScaleEstimate(long Parameters, double Bf16WeightBytes, double ApproximateAdamTrainingBytes, long GlobalTokensPerStep);
