using Grove.Core;

namespace Grove.Nn;

public static class Graph {
    /// <summary>Graph convolution layer. adjacency [nodes, nodes] of 0 and 1, nodeFeatures [nodes, features].</summary>
    public static Tensor GcnLayer(Tensor adjacency, Tensor nodeFeatures, Tensor weights) {
        var withSelfLoops = adjacency + Tensor.Eye(adjacency.Size(0));
        var inverseRootDegree = withSelfLoops.Sum(1).Pow(-0.5f);
        var normalized = inverseRootDegree.Unsqueeze(1) * withSelfLoops * inverseRootDegree.Unsqueeze(0);
        return Activations.Relu(normalized.MatMul(nodeFeatures).MatMul(weights));
    }
}
