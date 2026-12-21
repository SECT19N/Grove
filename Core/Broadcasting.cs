namespace Grove.Core;

/// <summary>Shapes line up from the right. Each pair of sizes must match, or one of them must be 1.</summary>
public static class Broadcasting {
    public static int[] Shape(int[] leftShape, int[] rightShape) {
        int rank = Math.Max(leftShape.Length, rightShape.Length);
        var result = new int[rank];
        for (int dim = 0; dim < rank; dim++) {
            int leftSize = dim < rank - leftShape.Length ? 1 : leftShape[dim - (rank - leftShape.Length)];
            int rightSize = dim < rank - rightShape.Length ? 1 : rightShape[dim - (rank - rightShape.Length)];
            if (leftSize != rightSize && leftSize != 1 && rightSize != 1) throw new ArgumentException("shapes do not broadcast");
            result[dim] = leftSize == 1 ? rightSize : leftSize;
        }
        return result;
    }

    /// <summary>Backward: sum the gradient back down to the input's shape.</summary>
    public static Tensor SumToShape(Tensor gradient, int[] shape) {
        while (gradient.Rank > shape.Length) gradient = gradient.Sum(0);
        for (int dim = 0; dim < shape.Length; dim++)
            if (shape[dim] == 1 && gradient.Size(dim) != 1) gradient = gradient.Sum(dim, keepDim: true);
        return gradient;
    }
}
