using Grove.Core;

namespace Grove.Nn;

/// <summary>Single steps of recurrent cells.</summary>
public static class Recurrent {
    /// <summary>One step of a plain recurrent network.</summary>
    /// <param name="input">Input at this time step.</param>
    /// <param name="hidden">Previous hidden state.</param>
    /// <param name="inputWeights">Weights for the input.</param>
    /// <param name="inputBias">Bias for the input.</param>
    /// <param name="hiddenWeights">Weights for the hidden state.</param>
    /// <param name="hiddenBias">Bias for the hidden state.</param>
    /// <returns>The new hidden state.</returns>
    public static Tensor RnnCell(Tensor input, Tensor hidden, Tensor inputWeights, Tensor inputBias, Tensor hiddenWeights, Tensor hiddenBias)
        => (input.MatMul(inputWeights.T) + inputBias + hidden.MatMul(hiddenWeights.T) + hiddenBias).Tanh();

    /// <summary>One LSTM step.</summary>
    /// <param name="input">Input at this time step.</param>
    /// <param name="hidden">Previous hidden state.</param>
    /// <param name="cell">Previous cell state.</param>
    /// <param name="inputWeights">Weights for the input.</param>
    /// <param name="hiddenWeights">Weights for the hidden state.</param>
    /// <param name="bias">Bias for all gates.</param>
    /// <returns>The new hidden and cell states.</returns>
    public static (Tensor Hidden, Tensor Cell) LstmCell(Tensor input, Tensor hidden, Tensor cell,
                                                        Tensor inputWeights, Tensor hiddenWeights, Tensor bias) {
        return LstmStep(input.MatMul(inputWeights.T) + bias, hidden, cell, hiddenWeights.T);
    }

    /// <summary>The LSTM step after the input was multiplied and the bias added, with turned weights. A layer does both once for all time steps.</summary>
    internal static (Tensor Hidden, Tensor Cell) LstmStep(Tensor fromInput, Tensor hidden, Tensor cell, Tensor turnedWeights) {
        Tensor gates = fromInput + hidden.MatMul(turnedWeights);
        int hiddenSize = hidden.Size(-1);
        Tensor inputGate = gates.Slice(-1, 0, hiddenSize).Sigmoid();
        Tensor forgetGate = gates.Slice(-1, hiddenSize, 2 * hiddenSize).Sigmoid();
        Tensor candidate = gates.Slice(-1, 2 * hiddenSize, 3 * hiddenSize).Tanh();
        Tensor outputGate = gates.Slice(-1, 3 * hiddenSize, 4 * hiddenSize).Sigmoid();
        cell = forgetGate * cell + inputGate * candidate;
        return (outputGate * cell.Tanh(), cell);
    }

    /// <summary>One GRU step.</summary>
    /// <param name="input">Input at this time step.</param>
    /// <param name="hidden">Previous hidden state.</param>
    /// <param name="inputWeights">Weights for the input.</param>
    /// <param name="inputBias">Bias for the input.</param>
    /// <param name="hiddenWeights">Weights for the hidden state.</param>
    /// <param name="hiddenBias">Bias for the hidden state.</param>
    /// <returns>The new hidden state.</returns>
    public static Tensor GruCell(Tensor input, Tensor hidden, Tensor inputWeights, Tensor inputBias, Tensor hiddenWeights, Tensor hiddenBias) {
        return GruStep(input.MatMul(inputWeights.T) + inputBias, hidden, hidden.MatMul(hiddenWeights.T) + hiddenBias);
    }

    /// <summary>The GRU step after input and hidden state were multiplied.</summary>
    internal static Tensor GruStep(Tensor fromInput, Tensor hidden, Tensor fromHidden) {
        int hiddenSize = hidden.Size(-1);
        Tensor resetGate = (fromInput.Slice(-1, 0, hiddenSize) + fromHidden.Slice(-1, 0, hiddenSize)).Sigmoid();
        Tensor updateGate = (fromInput.Slice(-1, hiddenSize, 2 * hiddenSize) + fromHidden.Slice(-1, hiddenSize, 2 * hiddenSize)).Sigmoid();
        Tensor candidate = (fromInput.Slice(-1, 2 * hiddenSize, 3 * hiddenSize)
                         + resetGate * fromHidden.Slice(-1, 2 * hiddenSize, 3 * hiddenSize)).Tanh();
        return (1f - updateGate) * candidate + updateGate * hidden;
    }
}
