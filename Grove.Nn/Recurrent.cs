using Grove.Core;

namespace Grove.Nn;

public static class Recurrent {
    public static Tensor RnnCell(Tensor input, Tensor hidden, Tensor inputWeights, Tensor inputBias, Tensor hiddenWeights, Tensor hiddenBias)
        => (input.MatMul(inputWeights.T) + inputBias + hidden.MatMul(hiddenWeights.T) + hiddenBias).Tanh();

    /// <summary>inputWeights [4 * hiddenSize, inputSize], hiddenWeights [4 * hiddenSize, hiddenSize]. Gates are packed as input, forget, candidate, output.</summary>
    public static (Tensor Hidden, Tensor Cell) LstmCell(Tensor input, Tensor hidden, Tensor cell,
                                                        Tensor inputWeights, Tensor hiddenWeights, Tensor bias) {
        var gates = input.MatMul(inputWeights.T) + hidden.MatMul(hiddenWeights.T) + bias;
        int hiddenSize = hidden.Size(-1);
        var inputGate = gates.Slice(-1, 0, hiddenSize).Sigmoid();
        var forgetGate = gates.Slice(-1, hiddenSize, 2 * hiddenSize).Sigmoid();
        var candidate = gates.Slice(-1, 2 * hiddenSize, 3 * hiddenSize).Tanh();
        var outputGate = gates.Slice(-1, 3 * hiddenSize, 4 * hiddenSize).Sigmoid();
        cell = forgetGate * cell + inputGate * candidate;
        return (outputGate * cell.Tanh(), cell);
    }

    /// <summary>inputWeights [3 * hiddenSize, inputSize], hiddenWeights [3 * hiddenSize, hiddenSize]. Gates are packed as reset, update, candidate.</summary>
    public static Tensor GruCell(Tensor input, Tensor hidden, Tensor inputWeights, Tensor inputBias, Tensor hiddenWeights, Tensor hiddenBias) {
        var fromInput = input.MatMul(inputWeights.T) + inputBias;
        var fromHidden = hidden.MatMul(hiddenWeights.T) + hiddenBias;
        int hiddenSize = hidden.Size(-1);
        var resetGate = (fromInput.Slice(-1, 0, hiddenSize) + fromHidden.Slice(-1, 0, hiddenSize)).Sigmoid();
        var updateGate = (fromInput.Slice(-1, hiddenSize, 2 * hiddenSize) + fromHidden.Slice(-1, hiddenSize, 2 * hiddenSize)).Sigmoid();
        var candidate = (fromInput.Slice(-1, 2 * hiddenSize, 3 * hiddenSize)
                         + resetGate * fromHidden.Slice(-1, 2 * hiddenSize, 3 * hiddenSize)).Tanh();
        return (1f - updateGate) * candidate + updateGate * hidden;
    }
}
