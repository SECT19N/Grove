using Grove.Core;
using Grove.Nn;

namespace Grove.Train;

public static class Distillation {
    /// <summary>The temperature softens both distributions. Its square keeps the gradient size steady as it changes.</summary>
    public static Tensor Loss(Tensor studentLogits, Tensor teacherLogits, Tensor labels, float temperature = 2f, float alpha = 0.5f) {
        var teacher = Activations.LogSoftmax(teacherLogits.Detach() / temperature, -1);
        var student = Activations.LogSoftmax(studentLogits / temperature, -1);
        var divergence = Losses.KlDiv(teacher, student);
        return alpha * temperature * temperature * divergence + (1 - alpha) * Losses.CrossEntropy(studentLogits, labels);
    }
}
