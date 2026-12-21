using Grove.Core;

namespace Grove.Optim;

/// <summary>State tensors start as null and are created on the first step. step counts from 1.</summary>
public static class Optimizers {
    public static void SgdStep(Parameter parameter, ref Tensor? velocity, float learningRate, float momentum = 0, bool nesterov = false) {
        var gradient = parameter.Grad;
        if (momentum != 0) {
            velocity = velocity is null ? gradient : momentum * velocity + gradient;
            gradient = nesterov ? gradient + momentum * velocity : velocity;
        }
        parameter.Value = parameter.Value - learningRate * gradient;
    }

    public static void AdagradStep(Parameter parameter, ref Tensor? squaredSum, float learningRate, float epsilon = 1e-10f) {
        squaredSum = (squaredSum ?? Tensor.Zeros(parameter.Value.Shape)) + parameter.Grad.Square();
        parameter.Value = parameter.Value - learningRate * parameter.Grad / (squaredSum.Sqrt() + epsilon);
    }

    public static void RmspropStep(Parameter parameter, ref Tensor? squaredAverage, float learningRate,
                                   float decay = 0.99f, float epsilon = 1e-8f) {
        squaredAverage = decay * (squaredAverage ?? Tensor.Zeros(parameter.Value.Shape)) + (1 - decay) * parameter.Grad.Square();
        parameter.Value = parameter.Value - learningRate * parameter.Grad / (squaredAverage.Sqrt() + epsilon);
    }

    /// <summary>decoupled = true is AdamW; false adds the decay to the gradient (L2).</summary>
    public static void AdamStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? secondMoment, int step, float learningRate,
                                float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f, float weightDecay = 0,
                                bool decoupled = true) {
        var gradient = parameter.Grad;
        if (weightDecay != 0 && !decoupled) gradient = gradient + weightDecay * parameter.Value;
        firstMoment = beta1 * (firstMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta1) * gradient;
        secondMoment = beta2 * (secondMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta2) * gradient.Square();
        var correctedFirst = firstMoment / (1 - MathF.Pow(beta1, step));
        var correctedSecond = secondMoment / (1 - MathF.Pow(beta2, step));
        var update = correctedFirst / (correctedSecond.Sqrt() + epsilon);
        if (weightDecay != 0 && decoupled) update = update + weightDecay * parameter.Value;
        parameter.Value = parameter.Value - learningRate * update;
    }

    public static void LionStep(Parameter parameter, ref Tensor? momentum, float learningRate,
                                float beta1 = 0.9f, float beta2 = 0.99f, float weightDecay = 0) {
        momentum ??= Tensor.Zeros(parameter.Value.Shape);
        var direction = beta1 * momentum + (1 - beta1) * parameter.Grad;
        parameter.Value = parameter.Value - learningRate * (direction.Sign() + weightDecay * parameter.Value);
        momentum = beta2 * momentum + (1 - beta2) * parameter.Grad;
    }

    /// <summary>Adam's step scaled per layer by a trust ratio. The ratio is 1 when either norm is 0.</summary>
    public static void LambStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? secondMoment, int step, float learningRate,
                                float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-6f, float weightDecay = 0.01f) {
        var gradient = parameter.Grad;
        firstMoment = beta1 * (firstMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta1) * gradient;
        secondMoment = beta2 * (secondMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta2) * gradient.Square();
        var correctedFirst = firstMoment / (1 - MathF.Pow(beta1, step));
        var correctedSecond = secondMoment / (1 - MathF.Pow(beta2, step));
        var update = correctedFirst / (correctedSecond.Sqrt() + epsilon) + weightDecay * parameter.Value;
        float weightNorm = parameter.Value.Square().Sum().Sqrt().Item();
        float updateNorm = update.Square().Sum().Sqrt().Item();
        float trustRatio = weightNorm > 0 && updateNorm > 0 ? weightNorm / updateNorm : 1f;
        parameter.Value = parameter.Value - learningRate * trustRatio * update;
    }

    /// <summary>
    /// For a matrix gradient [rows, columns]; keeps row and column statistics.
    /// With learningRate = null it uses max(1e-3, RMS(weights)) * min(1e-2, 1 / sqrt(step)).
    /// </summary>
    public static void AdafactorStep(Parameter parameter, ref Tensor? rowStatistic, ref Tensor? columnStatistic, int step,
                                     float? learningRate, float clipThreshold = 1f, float epsilon = 1e-30f) {
        var gradient = parameter.Grad;
        float decay = 1 - MathF.Pow(step, -0.8f);
        var squared = gradient.Square() + epsilon;
        rowStatistic = decay * (rowStatistic ?? Tensor.Zeros(gradient.Size(0), 1)) + (1 - decay) * squared.Mean(1, keepDim: true);       // [rows, 1]
        columnStatistic = decay * (columnStatistic ?? Tensor.Zeros(1, gradient.Size(1))) + (1 - decay) * squared.Mean(0, keepDim: true); // [1, columns]
        var update = gradient / (rowStatistic * columnStatistic / rowStatistic.Mean()).Sqrt();
        float updateRms = update.Square().Mean().Sqrt().Item();
        float rate = learningRate
                     ?? MathF.Max(1e-3f, parameter.Value.Square().Mean().Sqrt().Item()) * MathF.Min(1e-2f, 1f / MathF.Sqrt(step));
        parameter.Value = parameter.Value - rate * update / MathF.Max(1f, updateRms / clipThreshold);
    }

    /// <summary>Orthogonalizes a matrix with Newton-Schulz steps.</summary>
    public static Tensor NewtonSchulz5(Tensor gradient, int steps = 5) {
        const float linear = 3.4445f, cubic = -4.7750f, quintic = 2.0315f;
        bool tall = gradient.Size(0) > gradient.Size(1);
        var matrix = tall ? gradient.T : gradient;                        // keeps the Gram matrix the small square
        matrix = matrix / (matrix.Square().Sum().Sqrt() + 1e-7f);
        for (int iteration = 0; iteration < steps; iteration++) {
            var gram = matrix.MatMul(matrix.T);
            matrix = linear * matrix + (cubic * gram + quintic * gram.MatMul(gram)).MatMul(matrix);
        }
        return tall ? matrix.T : matrix;
    }

    /// <summary>Muon, for 2D weights only. Embeddings, the output head and 1D parameters stay on AdamW.</summary>
    public static void MuonStep(Parameter parameter, ref Tensor? buffer, float learningRate, float momentum = 0.95f) {
        buffer = momentum * (buffer ?? Tensor.Zeros(parameter.Grad.Shape)) + parameter.Grad;
        var orthogonalized = NewtonSchulz5(parameter.Grad + momentum * buffer);
        float scale = MathF.Sqrt(MathF.Max(1f, (float) parameter.Value.Size(0) / parameter.Value.Size(1)));
        parameter.Value = parameter.Value - learningRate * scale * orthogonalized;
    }
}
