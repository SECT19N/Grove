using Grove.Core;
using Grove.Nn;

namespace Grove.Train;

/// <summary>Training a small model to copy a large one.</summary>
public static class Distillation {
    /// <summary>The temperature softens both distributions. Its square keeps the gradient size steady as it changes.</summary>
    /// <param name="studentLogits">Scores from the model being trained.</param>
    /// <param name="teacherLogits">Scores from the larger model.</param>
    /// <param name="labels">True class ids.</param>
    /// <param name="temperature">Higher values soften the probabilities.</param>
    /// <param name="alpha">Share of the teacher term.</param>
    /// <returns>The loss.</returns>
    public static Tensor Loss(Tensor studentLogits, Tensor teacherLogits, Tensor labels, float temperature = 2f, float alpha = 0.5f) {
        Tensor teacher = Activations.LogSoftmax(teacherLogits.Detach() / temperature, -1);
        Tensor student = Activations.LogSoftmax(studentLogits / temperature, -1);
        Tensor divergence = Losses.KlDiv(teacher, student);
        return alpha * temperature * temperature * divergence + (1 - alpha) * Losses.CrossEntropy(studentLogits, labels);
    }
}
