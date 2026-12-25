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
    /// <param name="input">Features of one time step.</param>
    /// <param name="hidden">Previous hidden state.</param>
    /// <param name="cell">Cell state, updated by layers that have one.</param>
    /// <param name="inputWeights">Weights applied to the input.</param>
    /// <param name="hiddenWeights">Weights applied to the hidden state.</param>
    /// <param name="bias">Learned offsets.</param>
    /// <returns>The new hidden state.</returns>
    private protected abstract Tensor Step(Tensor input, Tensor hidden, ref Tensor cell, Tensor inputWeights, Tensor hiddenWeights,
                                           Tensor bias);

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
        for (int step = 0; step < length; step++) {
            int time = backwards ? length - 1 - step : step;
            Tensor current = input.Slice(1, time, time + 1).Squeeze(1);
            hidden = Step(current, hidden, ref cell, inputWeights[index]!.Value, hiddenWeights[index]!.Value, biases[index]!.Value);
            outputs[time] = hidden.Unsqueeze(1);
        }
        return Tensor.Cat(1, outputs);
    }
}

/// <summary>Plain recurrent layer with a tanh state.</summary>
public sealed class Rnn : RecurrentLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layers">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    public Rnn(int units, int layers = 1, bool bidirectional = false) : base(1, units, layers, bidirectional) {
        Remember(new { units, layers, bidirectional }); }

    /// <inheritdoc/>
    private protected override Tensor Step(Tensor input, Tensor hidden, ref Tensor cell, Tensor inputWeights, Tensor hiddenWeights,
                                           Tensor bias)
        => Recurrent.RnnCell(input, hidden, inputWeights, bias, hiddenWeights, Tensor.Zeros(Units));
}

/// <summary>Long short-term memory layer.</summary>
public sealed class Lstm : RecurrentLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layers">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    public Lstm(int units, int layers = 1, bool bidirectional = false) : base(4, units, layers, bidirectional) {
        Remember(new { units, layers, bidirectional }); }

    /// <inheritdoc/>
    private protected override Tensor Step(Tensor input, Tensor hidden, ref Tensor cell, Tensor inputWeights, Tensor hiddenWeights,
                                           Tensor bias) {
        (Tensor newHidden, Tensor newCell) = Recurrent.LstmCell(input, hidden, cell, inputWeights, hiddenWeights, bias);
        cell = newCell;
        return newHidden;
    }
}

/// <summary>Gated recurrent unit layer.</summary>
public sealed class Gru : RecurrentLayer {
    /// <summary>Creates the layer.</summary>
    /// <param name="units">Size of the hidden state.</param>
    /// <param name="layers">Number of stacked layers.</param>
    /// <param name="bidirectional">Also read the sequence from the end.</param>
    public Gru(int units, int layers = 1, bool bidirectional = false) : base(3, units, layers, bidirectional) {
        Remember(new { units, layers, bidirectional }); }

    /// <inheritdoc/>
    private protected override Tensor Step(Tensor input, Tensor hidden, ref Tensor cell, Tensor inputWeights, Tensor hiddenWeights,
                                           Tensor bias)
        => Recurrent.GruCell(input, hidden, inputWeights, bias, hiddenWeights, Tensor.Zeros(3 * Units));
}
