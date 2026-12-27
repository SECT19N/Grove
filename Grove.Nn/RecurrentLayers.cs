using Grove.Core;

namespace Grove.Nn;

/// <summary>Shared code of the recurrent layers: stacking and both directions. Input is [batch, time, features], output is [batch, time, units * directions].</summary>
public abstract class RecurrentLayer : Module {
    private readonly int units;
    private readonly int layerCount;
    private readonly int directions;
    private readonly int gates;
    private readonly Parameter?[] inputWeights;
    private readonly Parameter?[] hiddenWeights;
    private readonly Parameter?[] biases;

    /// <summary>Stores the settings shared by all recurrent layers.</summary>
    /// <param name="gates">Number of weight blocks one cell needs.</param>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layerCount">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    private protected RecurrentLayer(int gates, int units, int layerCount, bool bidirectional) {
        this.gates = gates;
        this.units = units;
        this.layerCount = layerCount;
        directions = bidirectional ? 2 : 1;
        inputWeights = new Parameter?[layerCount * directions];
        hiddenWeights = new Parameter?[layerCount * directions];
        biases = new Parameter?[layerCount * directions];
    }

    /// <summary>Size of the hidden state.</summary>
    private protected int Units => units;

    /// <inheritdoc/>
    protected override Tensor Run(Tensor input) {
        for (int layer = 0; layer < layerCount; layer++) {
            Tensor[] outputs = new Tensor[directions];
            for (int direction = 0; direction < directions; direction++) {
                outputs[direction] = Run(input, layer * directions + direction, direction is 1);
            }
            input = directions is 1 ? outputs[0] : Tensor.Cat(2, outputs);
        }
        return input;
    }

    /// <summary>One time step. Returns the new hidden state and updates the cell state.</summary>
    /// <param name="fromInput">Features of one time step, already multiplied by their weights and with the bias added.</param>
    /// <param name="hidden">Previous hidden state.</param>
    /// <param name="cell">Cell state, updated by layers that have one.</param>
    /// <param name="turnedWeights">Weights applied to the hidden state, [units, gates * units].</param>
    /// <returns>The new hidden state.</returns>
    private protected abstract Tensor Step(Tensor fromInput, Tensor hidden, ref Tensor cell, Tensor turnedWeights);

    /// <summary>Runs one layer in one direction over the whole sequence.</summary>
    /// <param name="input">Tensor shaped [batch, time, features].</param>
    /// <param name="index">Which layer and direction.</param>
    /// <param name="backwards">Read from the last step to the first.</param>
    /// <returns>The hidden states, shaped [batch, time, units].</returns>
    private Tensor Run(Tensor input, int index, bool backwards) {
        if (inputWeights[index] is null) {
            inputWeights[index] = AddParameter($"inputWeights{index}", Initializers.XavierUniform([gates * units, input.Size(2)]));
            hiddenWeights[index] = AddParameter($"hiddenWeights{index}", Initializers.XavierUniform([gates * units, units]));
            biases[index] = AddParameter($"biases{index}", Tensor.Zeros(gates * units));
        }
        int batch = input.Size(0), length = input.Size(1);
        Tensor hidden = Tensor.Zeros(batch, units);
        Tensor cell = Tensor.Zeros(batch, units);
        Tensor[] outputs = new Tensor[length];
        // Done once instead of in every time step.
        Tensor fromInput = input.MatMul(inputWeights[index]!.Value.T) + biases[index]!.Value, turnedWeights = hiddenWeights[index]!.Value.T;
        for (int step = 0; step < length; step++) {
            int time = backwards ? length - 1 - step : step;
            hidden = Step(fromInput.Slice(1, time, time + 1).Squeeze(1), hidden, ref cell, turnedWeights);
            outputs[time] = hidden.Unsqueeze(1);
        }
        return Tensor.Cat(1, outputs);
    }
}

/// <summary>Plain recurrent layer with a tanh state.</summary>
/// <remarks>Forgets quickly. Use <see cref="Gru"/> or <see cref="Lstm"/> for real tasks. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Rnn : RecurrentLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layers">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    public Rnn(int units, int layers = 1, bool bidirectional = false) : base(1, units, layers, bidirectional) {
        Remember(new { units, layers, bidirectional }); }

    /// <inheritdoc/>
    private protected override Tensor Step(Tensor fromInput, Tensor hidden, ref Tensor cell, Tensor turnedWeights) => (fromInput + hidden.MatMul(turnedWeights)).Tanh();
}

/// <summary>Long short-term memory layer.</summary>
/// <remarks>Use it for series and texts if there is little data, or if values arrive one by one. With much data, <see cref="TransformerEncoderLayer"/> usually does better. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Lstm" /></example>
public sealed class Lstm : RecurrentLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layers">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    public Lstm(int units, int layers = 1, bool bidirectional = false) : base(4, units, layers, bidirectional) {
        Remember(new { units, layers, bidirectional }); }

    /// <inheritdoc/>
    private protected override Tensor Step(Tensor fromInput, Tensor hidden, ref Tensor cell, Tensor turnedWeights) {
        (Tensor newHidden, Tensor newCell) = Recurrent.LstmStep(fromInput, hidden, cell, turnedWeights);
        cell = newCell;
        return newHidden;
    }
}

/// <summary>Gated recurrent unit layer.</summary>
/// <remarks>Use it like <see cref="Lstm"/>. It has fewer weights and is often as good. More in the <see href="https://sect19n.github.io/Grove/guides/networks.html">guide</see>.</remarks>
public sealed class Gru : RecurrentLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layers">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    public Gru(int units, int layers = 1, bool bidirectional = false) : base(3, units, layers, bidirectional) {
        Remember(new { units, layers, bidirectional }); }

    /// <inheritdoc/>
    private protected override Tensor Step(Tensor fromInput, Tensor hidden, ref Tensor cell, Tensor turnedWeights) => Recurrent.GruStep(fromInput, hidden, hidden.MatMul(turnedWeights));
}
