using Grove.Core;

namespace Grove.Optim;

/// <summary>Gradient processing.</summary>
/// <remarks>Use it in your own training loop. With a <c>Trainer</c>, set <c>ClipNorm</c> in its options. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Gradients" /></example>
public static class Gradients {
    /// <summary>Scales all gradients so their joint norm is at most maxNorm. Returns the norm before clipping. Weights without a gradient are left alone.</summary>
    /// <param name="parameters">Parameters whose gradients are used.</param>
    /// <param name="maxNorm">Largest allowed joint norm.</param>
    /// <returns>The total gradient norm before clipping.</returns>
    public static float ClipGradNorm(IEnumerable<Parameter> parameters, float maxNorm) {
        List<Parameter> list = [.. parameters.Where(parameter => parameter.Grad is not null)];
        float totalNorm = MathF.Sqrt(list.Sum(parameter => parameter.Grad.Square().Sum().Item()));
        float scale = MathF.Min(1f, maxNorm / (totalNorm + 1e-6f));
        foreach (Parameter? parameter in list) {
            parameter.Grad = parameter.Grad * scale;
        }
        return totalNorm;
    }

    /// <summary>Limits every gradient element to a range. Weights without a gradient are left alone.</summary>
    /// <param name="parameters">Parameters whose gradients are used.</param>
    /// <param name="limit">Largest allowed absolute value.</param>
    public static void ClipGradValue(IEnumerable<Parameter> parameters, float limit) {
        foreach (Parameter parameter in parameters.Where(parameter => parameter.Grad is not null)) {
            parameter.Grad = parameter.Grad.Clamp(-limit, limit);
        }
    }

    /// <summary>Moves averaged weights toward the model's weights.</summary>
    /// <param name="averaged">The averaged copy, which is updated.</param>
    /// <param name="model">The live weights.</param>
    /// <param name="decay">How much of the old average is kept.</param>
    public static void EmaUpdate(Parameter[] averaged, Parameter[] model, float decay = 0.999f) {
        for (int i = 0; i < averaged.Length; i++) {
            averaged[i].Value = decay * averaged[i].Value + (1 - decay) * model[i].Value.Detach();
        }
    }

    /// <summary>Limits every weight to a range. Wasserstein critics need this after each step.</summary>
    /// <param name="parameters">Weights to limit.</param>
    /// <param name="limit">Largest allowed absolute value.</param>
    public static void ClipWeights(IEnumerable<Parameter> parameters, float limit = 0.01f) {
        foreach (Parameter parameter in parameters) {
            parameter.Value = parameter.Value.Clamp(-limit, limit);
        }
    }
}
