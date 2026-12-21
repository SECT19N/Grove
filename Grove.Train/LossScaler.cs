using Grove.Core;

namespace Grove.Train;

/// <summary>fp16 loss scaling.</summary>
public sealed class LossScaler {
    public float Scale = 65536f;
    int cleanSteps;

    /// <summary>Call after backward on (loss * Scale). Returns true if the optimizer should step.</summary>
    public bool Unscale(IEnumerable<Parameter> parameters, int growthInterval = 2000) {
        var list = parameters.ToList();
        foreach (var parameter in list) parameter.Grad = parameter.Grad / Scale;
        bool finite = list.All(parameter => float.IsFinite(parameter.Grad.Abs().Sum().Item()));
        if (!finite) { Scale /= 2; cleanSteps = 0; return false; }
        if (++cleanSteps >= growthInterval) { Scale *= 2; cleanSteps = 0; }
        return true;
    }
}
