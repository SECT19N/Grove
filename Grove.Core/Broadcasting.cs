namespace Grove.Core;

/// <summary>Shapes line up from the right. Each pair of sizes must match, or one of them must be 1.</summary>
/// <remarks>This is why a table and a single row can be added. You rarely call this class yourself, but its rule explains most errors about shapes that do not fit.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Broadcasting" /></example>
public static class Broadcasting {
    /// <summary>The shape two tensors broadcast to.</summary>
    /// <param name="leftShape">Shape of the first tensor.</param>
    /// <param name="rightShape">Shape of the second tensor.</param>
    /// <returns>The broadcast shape.</returns>
    public static int[] Shape(int[] leftShape, int[] rightShape) {
        int rank = Math.Max(leftShape.Length, rightShape.Length);
        int[] result = new int[rank];
        for (int dim = 0; dim < rank; dim++) {
            int leftSize = dim < rank - leftShape.Length ? 1 : leftShape[dim - (rank - leftShape.Length)];
            int rightSize = dim < rank - rightShape.Length ? 1 : rightShape[dim - (rank - rightShape.Length)];
            if (leftSize != rightSize && leftSize is not 1 && rightSize is not 1) {
                throw new ArgumentException("shapes do not broadcast");
            }
            result[dim] = leftSize is 1 ? rightSize : leftSize;
        }
        return result;
    }

    /// <summary>Backward: sum the gradient back down to the input's shape.</summary>
    /// <param name="gradient">Gradient with the broadcast shape.</param>
    /// <param name="shape">Shape of the original input.</param>
    /// <returns>The gradient summed down to the given shape.</returns>
    public static Tensor SumToShape(Tensor gradient, int[] shape) {
        while (gradient.Rank > shape.Length) {
            gradient = gradient.Sum(0);
        }
        for (int dim = 0; dim < shape.Length; dim++) {
            if (shape[dim] is 1 && gradient.Size(dim) is not 1) {
                gradient = gradient.Sum(dim, keepDim: true);
            }
        }
        return gradient;
    }
}
