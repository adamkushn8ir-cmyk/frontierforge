namespace FrontierForge.Training;

public static class LearningRateSchedule
{
    public static double Cosine(int step, int totalSteps, int warmupSteps, double maximum, double minimum)
    {
        if (warmupSteps > 0 && step < warmupSteps) return maximum * (step + 1.0) / warmupSteps;
        if (step >= totalSteps) return minimum;
        var denominator = Math.Max(1, totalSteps - warmupSteps);
        var ratio = Math.Clamp((step - warmupSteps) / (double)denominator, 0.0, 1.0);
        return minimum + 0.5 * (maximum - minimum) * (1.0 + Math.Cos(Math.PI * ratio));
    }
}
