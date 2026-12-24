using FrontierForge.Config;

namespace FrontierForge.Utilities;

public static class ScaleEstimator
{
    public static ScaleEstimate Estimate(ModelConfig model, TrainingConfig training, int worldSize)
    {
        // Decoder-only dense transformer approximation with tied token embeddings.
        var d = (long)model.EmbeddingSize;
        var h = (long)model.MlpMultiplier * d;
        var perLayer = 4L * d * d + 2L * d * h + 4L * d;
        var embeddings = (long)model.VocabSize * d + (long)model.ContextLength * d;
        var output = model.TieEmbeddings ? 0 : (long)model.VocabSize * d;
        var parameters = embeddings + output + model.Layers * perLayer + 2L * d;
        var weightBytesBf16 = parameters * 2.0;
        var adamTrainingBytes = parameters * 16.0; // rough weights + grads + fp32 master + two optimizer moments
        var tokensPerStep = (long)training.MicroBatchSize * model.ContextLength * training.GradientAccumulationSteps * Math.Max(1, worldSize);
        return new ScaleEstimate(parameters, weightBytesBf16, adamTrainingBytes, tokensPerStep);
    }

    public static string FormatBytes(double bytes)
    {
        string[] units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
        var unit = 0;
        while (bytes >= 1024 && unit < units.Length - 1) { bytes /= 1024; unit++; }
        return $"{bytes:N2} {units[unit]}";
    }
}

public sealed record ScaleEstimate(long Parameters, double Bf16WeightBytes, double ApproximateAdamTrainingBytes, long GlobalTokensPerStep);
