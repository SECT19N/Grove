using Grove.Core;

namespace Grove.Nn;

/// <summary>Graph network layers.</summary>
public static class Graph {
    /// <summary>Graph convolution layer. adjacency [nodes, nodes] of 0 and 1, nodeFeatures [nodes, features].</summary>
    /// <param name="adjacency">Which nodes are connected.</param>
    /// <param name="nodeFeatures">One row per node.</param>
    /// <param name="weights">Feature projection.</param>
    /// <returns>New features for every node.</returns>
    public static Tensor GcnLayer(Tensor adjacency, Tensor nodeFeatures, Tensor weights) {
        Tensor withSelfLoops = adjacency + Tensor.Eye(adjacency.Size(0));
        Tensor inverseRootDegree = withSelfLoops.Sum(1).Pow(-0.5f);
        Tensor normalized = inverseRootDegree.Unsqueeze(1) * withSelfLoops * inverseRootDegree.Unsqueeze(0);
        return Activations.Relu(normalized.MatMul(nodeFeatures).MatMul(weights));
    }

    /// <summary>Graph attention layer. Each node also listens to itself.</summary>
    /// <param name="adjacency">1 where two nodes are linked, else 0. Shaped [nodes, nodes].</param>
    /// <param name="nodeFeatures">Tensor shaped [nodes, features].</param>
    /// <param name="weights">Weights shaped [features, units].</param>
    /// <param name="receiverWeights">Scores a node as the one that listens, [units, 1].</param>
    /// <param name="senderWeights">Scores a node as the one that is heard, [units, 1].</param>
    /// <returns>Tensor shaped [nodes, units].</returns>
    public static Tensor GatLayer(Tensor adjacency, Tensor nodeFeatures, Tensor weights, Tensor receiverWeights, Tensor senderWeights) {
        Tensor projected = nodeFeatures.MatMul(weights);
        Tensor scores = Activations.LeakyRelu(projected.MatMul(receiverWeights) + projected.MatMul(senderWeights).T, 0.2f);
        Tensor linked = adjacency + Tensor.Eye(adjacency.Size(0));
        return Activations.Softmax(scores.MaskedFill(linked.Eq(0f), float.NegativeInfinity)).MatMul(projected);
    }
}
