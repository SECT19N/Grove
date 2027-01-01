using Grove.Core;

namespace Grove.Optim;

/// <summary>State tensors start as null and are created on the first step. step counts from 1.</summary>
public static class Optimizers {
    /// <summary>Stochastic gradient descent, with optional momentum.</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="velocity">Momentum state.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="momentum">0 gives plain SGD.</param>
    /// <param name="nesterov">Use Nesterov momentum.</param>
    public static void SgdStep(Parameter parameter, ref Tensor? velocity, float learningRate, float momentum = 0, bool nesterov = false) {
        Tensor gradient = parameter.Grad;
        if (momentum is not 0 && Tensor.UpdateOnDevice(nesterov ? UpdateKind.Nesterov : UpdateKind.Momentum, parameter.Value, gradient, velocity, learningRate, momentum) is (Tensor weights, Tensor state)) {
            (parameter.Value, velocity) = (weights, state);
            return;
        }
        if (momentum is not 0) {
            velocity = velocity is null ? gradient : momentum * velocity + gradient;
            gradient = nesterov ? gradient + momentum * velocity : velocity;
        }
        parameter.Value = parameter.Value - learningRate * gradient;
    }

    /// <summary>Adagrad update.</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="squaredSum">Sum of all squared gradients so far.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void AdagradStep(Parameter parameter, ref Tensor? squaredSum, float learningRate, float epsilon = 1e-10f) {
        if (Tensor.UpdateOnDevice(UpdateKind.Adagrad, parameter.Value, parameter.Grad, squaredSum, learningRate, epsilon) is (Tensor weights, Tensor state)) {
            (parameter.Value, squaredSum) = (weights, state);
            return;
        }
        squaredSum = (squaredSum ?? Tensor.Zeros(parameter.Value.Shape)) + parameter.Grad.Square();
        parameter.Value = parameter.Value - learningRate * parameter.Grad / (squaredSum.Sqrt() + epsilon);
    }

    /// <summary>RMSprop update.</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="squaredAverage">Running average of squared gradients.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="decay">How much of the old average is kept.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void RmspropStep(Parameter parameter, ref Tensor? squaredAverage, float learningRate,
                                   float decay = 0.99f, float epsilon = 1e-8f) {
        if (Tensor.UpdateOnDevice(UpdateKind.RmsProp, parameter.Value, parameter.Grad, squaredAverage, learningRate, decay, epsilon) is (Tensor weights, Tensor state)) {
            (parameter.Value, squaredAverage) = (weights, state);
            return;
        }
        squaredAverage = decay * (squaredAverage ?? Tensor.Zeros(parameter.Value.Shape)) + (1 - decay) * parameter.Grad.Square();
        parameter.Value = parameter.Value - learningRate * parameter.Grad / (squaredAverage.Sqrt() + epsilon);
    }

    /// <summary>decoupled = true is AdamW; false adds the decay to the gradient (L2).</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="firstMoment">Running average of gradients.</param>
    /// <param name="secondMoment">Running average of squared gradients.</param>
    /// <param name="step">Step number, from 1.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first running average.</param>
    /// <param name="beta2">Decay of the second running average.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="weightDecay">How strongly weights are pulled toward zero. 0 turns it off.</param>
    /// <param name="decoupled">Decay the weights directly (AdamW).</param>
    public static void AdamStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? secondMoment, int step, float learningRate,
                                float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f, float weightDecay = 0,
                                bool decoupled = true) {
        Tensor gradient = parameter.Grad;
        if (weightDecay is not 0 && !decoupled) {
            gradient = gradient + weightDecay * parameter.Value;
        }
        (parameter.Value, firstMoment, secondMoment) = Tensor.AdamStep(parameter.Value, gradient, firstMoment, secondMoment, step, learningRate, beta1, beta2, epsilon, decoupled ? weightDecay : 0);
    }

    /// <summary>Lion update, which moves by the sign of the gradient average.</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="momentum">Running average of gradients.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first running average.</param>
    /// <param name="beta2">Decay of the second running average.</param>
    /// <param name="weightDecay">How strongly weights are pulled toward zero. 0 turns it off.</param>
    public static void LionStep(Parameter parameter, ref Tensor? momentum, float learningRate,
                                float beta1 = 0.9f, float beta2 = 0.99f, float weightDecay = 0) {
        if (Tensor.UpdateOnDevice(UpdateKind.Lion, parameter.Value, parameter.Grad, momentum, learningRate, beta1, beta2, weightDecay) is (Tensor weights, Tensor state)) {
            (parameter.Value, momentum) = (weights, state);
            return;
        }
        momentum ??= Tensor.Zeros(parameter.Value.Shape);
        Tensor direction = beta1 * momentum + (1 - beta1) * parameter.Grad;
        parameter.Value = parameter.Value - learningRate * (direction.Sign() + weightDecay * parameter.Value);
        momentum = beta2 * momentum + (1 - beta2) * parameter.Grad;
    }

    /// <summary>Adam's step scaled per layer by a trust ratio. The ratio is 1 when either norm is 0.</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="firstMoment">Running average of gradients.</param>
    /// <param name="secondMoment">Running average of squared gradients.</param>
    /// <param name="step">Step number, from 1.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first running average.</param>
    /// <param name="beta2">Decay of the second running average.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    /// <param name="weightDecay">How strongly weights are pulled toward zero. 0 turns it off.</param>
    public static void LambStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? secondMoment, int step, float learningRate,
                                float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-6f, float weightDecay = 0.01f) {
        Tensor gradient = parameter.Grad;
        firstMoment = beta1 * (firstMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta1) * gradient;
        secondMoment = beta2 * (secondMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta2) * gradient.Square();
        Tensor correctedFirst = firstMoment / (1 - MathF.Pow(beta1, step));
        Tensor correctedSecond = secondMoment / (1 - MathF.Pow(beta2, step));
        Tensor update = correctedFirst / (correctedSecond.Sqrt() + epsilon) + weightDecay * parameter.Value;
        float weightNorm = parameter.Value.Square().Sum().Sqrt().Item();
        float updateNorm = update.Square().Sum().Sqrt().Item();
        float trustRatio = weightNorm > 0 && updateNorm > 0 ? weightNorm / updateNorm : 1f;
        parameter.Value = parameter.Value - learningRate * trustRatio * update;
    }

    /// <summary>For a matrix gradient [rows, columns]; keeps row and column statistics. With learningRate = null it uses max(1e-3, RMS(weights)) * min(1e-2, 1 / sqrt(step)).</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="rowStatistic">Running statistic per row.</param>
    /// <param name="columnStatistic">Running statistic per column.</param>
    /// <param name="step">Step number, from 1.</param>
    /// <param name="learningRate">Step size, or null to pick it automatically.</param>
    /// <param name="clipThreshold">Largest allowed size of the update.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void AdafactorStep(Parameter parameter, ref Tensor? rowStatistic, ref Tensor? columnStatistic, int step,
                                     float? learningRate, float clipThreshold = 1f, float epsilon = 1e-30f) {
        Tensor gradient = parameter.Grad;
        float decay = 1 - MathF.Pow(step, -0.8f);
        Tensor squared = gradient.Square() + epsilon;
        rowStatistic = decay * (rowStatistic ?? Tensor.Zeros(gradient.Size(0), 1)) + (1 - decay) * squared.Mean(1, keepDim: true);       // [rows, 1]
        columnStatistic = decay * (columnStatistic ?? Tensor.Zeros(1, gradient.Size(1))) + (1 - decay) * squared.Mean(0, keepDim: true); // [1, columns]
        Tensor update = gradient / (rowStatistic * columnStatistic / rowStatistic.Mean()).Sqrt();
        float updateRms = update.Square().Mean().Sqrt().Item();
        float rate = learningRate
                     ?? MathF.Max(1e-3f, parameter.Value.Square().Mean().Sqrt().Item()) * MathF.Min(1e-2f, 1f / MathF.Sqrt(step));
        parameter.Value = parameter.Value - rate * update / MathF.Max(1f, updateRms / clipThreshold);
    }

    /// <summary>Orthogonalizes a matrix with Newton-Schulz steps.</summary>
    /// <param name="gradient">Matrix to orthogonalize.</param>
    /// <param name="steps">Number of iterations.</param>
    /// <returns>An approximately orthogonal matrix of the same shape.</returns>
    public static Tensor NewtonSchulz5(Tensor gradient, int steps = 5) {
        const float linear = 3.4445f, cubic = -4.7750f, quintic = 2.0315f;
        bool tall = gradient.Size(0) > gradient.Size(1);
        Tensor matrix = tall ? gradient.T : gradient;                        // keeps the Gram matrix the small square
        matrix = matrix / (matrix.Square().Sum().Sqrt() + 1e-7f);
        for (int iteration = 0; iteration < steps; iteration++) {
            Tensor gram = matrix.MatMul(matrix.T);
            matrix = linear * matrix + (cubic * gram + quintic * gram.MatMul(gram)).MatMul(matrix);
        }
        return tall ? matrix.T : matrix;
    }

    /// <summary>Muon, for 2D weights only. Embeddings, the output head and 1D parameters stay on AdamW.</summary>
    /// <param name="parameter">Weights and their gradient. The weights are replaced.</param>
    /// <param name="buffer">Momentum state.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="momentum">How much of the past is kept.</param>
    public static void MuonStep(Parameter parameter, ref Tensor? buffer, float learningRate, float momentum = 0.95f) {
        buffer = momentum * (buffer ?? Tensor.Zeros(parameter.Grad.Shape)) + parameter.Grad;
        Tensor orthogonalized = NewtonSchulz5(parameter.Grad + momentum * buffer);
        float scale = MathF.Sqrt(MathF.Max(1f, (float) parameter.Value.Size(0) / parameter.Value.Size(1)));
        parameter.Value = parameter.Value - learningRate * scale * orthogonalized;
    }

    /// <summary>Adadelta: the step size comes from the size of earlier updates.</summary>
    /// <param name="parameter">Weights and their gradient.</param>
    /// <param name="squaredGradient">Running average of squared gradients. Start with null.</param>
    /// <param name="squaredUpdate">Running average of squared updates. Start with null.</param>
    /// <param name="learningRate">Multiplier on the update.</param>
    /// <param name="rho">Decay of the running averages.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void AdadeltaStep(Parameter parameter, ref Tensor? squaredGradient, ref Tensor? squaredUpdate, float learningRate,
                                    float rho = 0.9f, float epsilon = 1e-6f) {
        Tensor gradient = parameter.Grad;
        squaredGradient = rho * (squaredGradient ?? Tensor.Zeros(gradient.Shape)) + (1 - rho) * gradient.Square();
        squaredUpdate ??= Tensor.Zeros(gradient.Shape);
        Tensor update = (squaredUpdate + epsilon).Sqrt() / (squaredGradient + epsilon).Sqrt() * gradient;
        squaredUpdate = rho * squaredUpdate + (1 - rho) * update.Square();
        parameter.Value = parameter.Value - learningRate * update;
    }

    /// <summary>Adam with the largest recent gradient in place of the second moment.</summary>
    /// <param name="parameter">Weights and their gradient.</param>
    /// <param name="firstMoment">Running average of gradients. Start with null.</param>
    /// <param name="largest">Decayed largest gradient size. Start with null.</param>
    /// <param name="step">Step number, starting at 1.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the largest gradient size.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void AdamaxStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? largest, int step, float learningRate,
                                  float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) {
        Tensor gradient = parameter.Grad;
        firstMoment = beta1 * (firstMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta1) * gradient;
        largest = (beta2 * (largest ?? Tensor.Zeros(gradient.Shape))).Maximum(gradient.Abs() + epsilon);
        parameter.Value = parameter.Value - learningRate / (1 - MathF.Pow(beta1, step)) * firstMoment / largest;
    }

    /// <summary>Adam with Nesterov momentum.</summary>
    /// <param name="parameter">Weights and their gradient.</param>
    /// <param name="firstMoment">Running average of gradients. Start with null.</param>
    /// <param name="secondMoment">Running average of squared gradients. Start with null.</param>
    /// <param name="step">Step number, starting at 1.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void NAdamStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? secondMoment, int step, float learningRate,
                                 float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) {
        Tensor gradient = parameter.Grad;
        firstMoment = beta1 * (firstMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta1) * gradient;
        secondMoment = beta2 * (secondMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta2) * gradient.Square();
        Tensor lookAhead = beta1 * firstMoment / (1 - MathF.Pow(beta1, step + 1))
                         + (1 - beta1) * gradient / (1 - MathF.Pow(beta1, step));
        Tensor correctedSecond = secondMoment / (1 - MathF.Pow(beta2, step));
        parameter.Value = parameter.Value - learningRate * lookAhead / (correctedSecond.Sqrt() + epsilon);
    }

    /// <summary>Adam that uses plain momentum until the second moment is reliable.</summary>
    /// <param name="parameter">Weights and their gradient.</param>
    /// <param name="firstMoment">Running average of gradients. Start with null.</param>
    /// <param name="secondMoment">Running average of squared gradients. Start with null.</param>
    /// <param name="step">Step number, starting at 1.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void RAdamStep(Parameter parameter, ref Tensor? firstMoment, ref Tensor? secondMoment, int step, float learningRate,
                                 float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) {
        Tensor gradient = parameter.Grad;
        firstMoment = beta1 * (firstMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta1) * gradient;
        secondMoment = beta2 * (secondMoment ?? Tensor.Zeros(gradient.Shape)) + (1 - beta2) * gradient.Square();
        Tensor correctedFirst = firstMoment / (1 - MathF.Pow(beta1, step));
        double decayed = Math.Pow(beta2, step);
        double longestLength = 2 / (1 - (double) beta2) - 1;
        double length = longestLength - 2 * step * decayed / (1 - decayed);
        if (length <= 5) {
            parameter.Value = parameter.Value - learningRate * correctedFirst;
            return;
        }
        float rectification = (float) Math.Sqrt((length - 4) / (longestLength - 4) * (length - 2) / length
                                                * longestLength / (longestLength - 2));
        Tensor correctedSecond = secondMoment / (1 - (float) decayed);
        parameter.Value = parameter.Value - learningRate * rectification * correctedFirst / (correctedSecond.Sqrt() + epsilon);
    }

    /// <summary>Adam whose two moments are stored in 8 bits.</summary>
    /// <param name="parameter">Weights and their gradient.</param>
    /// <param name="firstMoment">Compressed first moment. Start with null.</param>
    /// <param name="secondMoment">Compressed second moment. Start with null.</param>
    /// <param name="step">Step number, starting at 1.</param>
    /// <param name="learningRate">Step size.</param>
    /// <param name="beta1">Decay of the first moment.</param>
    /// <param name="beta2">Decay of the second moment.</param>
    /// <param name="epsilon">Small number that avoids dividing by zero.</param>
    public static void EightBitAdamStep(Parameter parameter, ref QuantizedState? firstMoment, ref QuantizedState? secondMoment,
                                        int step, float learningRate, float beta1 = 0.9f, float beta2 = 0.999f,
                                        float epsilon = 1e-8f) {
        int[] shape = parameter.Value.Shape;
        Tensor? first = firstMoment?.ToTensor(shape);
        Tensor? second = secondMoment?.ToTensor(shape);
        AdamStep(parameter, ref first, ref second, step, learningRate, beta1, beta2, epsilon);
        firstMoment = QuantizedState.From(first!);
        secondMoment = QuantizedState.From(second!);
    }

    /// <summary>The L-BFGS search direction. Subtract it from the weights to go downhill.</summary>
    /// <param name="gradient">Current gradient.</param>
    /// <param name="steps">Recent changes of the weights, oldest first.</param>
    /// <param name="gradientChanges">Change of the gradient over each of those steps.</param>
    /// <returns>The search direction.</returns>
    public static Tensor LbfgsDirection(Tensor gradient, IReadOnlyList<Tensor> steps, IReadOnlyList<Tensor> gradientChanges) {
        if (steps.Count is 0) {
            return gradient;
        }
        float[] weights = new float[steps.Count];
        float[] inverseCurvatures = new float[steps.Count];
        Tensor direction = gradient;
        for (int i = steps.Count - 1; i >= 0; i--) {
            inverseCurvatures[i] = 1f / Dot(gradientChanges[i], steps[i]);
            weights[i] = inverseCurvatures[i] * Dot(steps[i], direction);
            direction = direction - weights[i] * gradientChanges[i];
        }
        int newest = steps.Count - 1;
        direction = Dot(steps[newest], gradientChanges[newest]) / Dot(gradientChanges[newest], gradientChanges[newest]) * direction;
        for (int i = 0; i < steps.Count; i++) {
            float correction = inverseCurvatures[i] * Dot(gradientChanges[i], direction);
            direction = direction + (weights[i] - correction) * steps[i];
        }
        return direction;
    }

    /// <summary>Dot product of two tensors of the same shape.</summary>
    /// <param name="left">First tensor.</param>
    /// <param name="right">Second tensor.</param>
    /// <returns>The sum of the element-wise products.</returns>
    static float Dot(Tensor left, Tensor right) => (left * right).Sum().Item();
}
