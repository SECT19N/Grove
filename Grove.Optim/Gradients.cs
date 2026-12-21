using Grove.Core;

namespace Grove.Optim;

public static class Gradients {
    /// <summary>Scales all gradients so their joint norm is at most maxNorm. Returns the norm before clipping.</summary>
    public static float ClipGradNorm(IEnumerable<Parameter> parameters, float maxNorm) {
        var list = parameters.ToList();
        float totalNorm = MathF.Sqrt(list.Sum(parameter => parameter.Grad.Square().Sum().Item()));
        float scale = MathF.Min(1f, maxNorm / (totalNorm + 1e-6f));
        foreach (var parameter in list) parameter.Grad = parameter.Grad * scale;
        return totalNorm;
    }

    public static void ClipGradValue(IEnumerable<Parameter> parameters, float limit) {
        foreach (var parameter in parameters) parameter.Grad = parameter.Grad.Clamp(-limit, limit);
    }

    public static void EmaUpdate(Parameter[] averaged, Parameter[] model, float decay = 0.999f) {
        for (int i = 0; i < averaged.Length; i++)
            averaged[i].Value = decay * averaged[i].Value + (1 - decay) * model[i].Value.Detach();
    }
}
