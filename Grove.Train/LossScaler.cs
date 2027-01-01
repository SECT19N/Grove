using Grove.Core;

namespace Grove.Train;

/// <summary>fp16 loss scaling.</summary>
public sealed class LossScaler {
    /// <summary>Factor the loss is multiplied by.</summary>
    public float Scale = 65536f;
    int cleanSteps;

    /// <summary>Call after backward on (loss * Scale). Returns true if the optimizer should step.</summary>
    /// <param name="parameters">Parameters whose gradients are unscaled.</param>
    /// <param name="growthInterval">Clean steps before the scale doubles.</param>
    /// <returns>True if every gradient is finite, so the step can be taken.</returns>
    public bool Unscale(IEnumerable<Parameter> parameters, int growthInterval = 2000) {
        List<Parameter> list = [.. parameters.Where(parameter => parameter.Grad is not null)];
        foreach (Parameter? parameter in list) {
            parameter.Grad = parameter.Grad / Scale;
        }
        bool finite = list.All(parameter => float.IsFinite(parameter.Grad.Abs().Sum().Item()));
        if (!finite) { Scale /= 2; cleanSteps = 0; return false; }
        if (++cleanSteps >= growthInterval) { Scale *= 2; cleanSteps = 0; }
        return true;
    }
}
