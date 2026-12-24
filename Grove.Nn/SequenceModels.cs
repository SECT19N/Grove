using Grove.Core;

namespace Grove.Nn;

/// <summary>State space and related sequence models.</summary>
public static class SequenceModels {
    /// <summary>The Mamba recurrence.</summary>
    /// <param name="input">Input sequence.</param>
    /// <param name="stepSize">Step size per time and channel.</param>
    /// <param name="decay">Negative decay rates.</param>
    /// <param name="inputMatrix">How the input enters the state.</param>
    /// <param name="outputMatrix">How the state is read out.</param>
    /// <param name="passThrough">Weight of the direct input-to-output path.</param>
    /// <returns>Outputs indexed [time, feature].</returns>
    public static float[,] SelectiveScan(float[,] input, float[,] stepSize, float[,] decay,
                                         float[,] inputMatrix, float[,] outputMatrix, float[] passThrough) {
        int timeSteps = input.GetLength(0), channels = input.GetLength(1), states = decay.GetLength(1);
        float[,] hidden = new float[channels, states];
        float[,] output = new float[timeSteps, channels];
        for (int time = 0; time < timeSteps; time++) {
            for (int channel = 0; channel < channels; channel++) {
                float sum = 0;
                for (int state = 0; state < states; state++) {
                    float keep = MathF.Exp(stepSize[time, channel] * decay[channel, state]);
                    hidden[channel, state] = keep * hidden[channel, state]
                                             + stepSize[time, channel] * inputMatrix[time, state] * input[time, channel];
                    sum += outputMatrix[time, state] * hidden[channel, state];
                }
                output[time, channel] = sum + passThrough[channel] * input[time, channel];
            }
        }
        return output;
    }

    /// <summary>RWKV v4 recurrence for one channel, with a decay above 0 and a bonus for the current token. Large keys can overflow the exps.</summary>
    /// <param name="keys">Key at each time step.</param>
    /// <param name="values">Value at each time step.</param>
    /// <param name="decay">How fast the past fades.</param>
    /// <param name="currentBonus">Extra weight for the current token.</param>
    /// <returns>The weighted value at each step.</returns>
    public static float[] Wkv(float[] keys, float[] values, float decay, float currentBonus) {
        int timeSteps = keys.Length;
        float[] output = new float[timeSteps];
        float numerator = 0, denominator = 0, keep = MathF.Exp(-decay);
        for (int time = 0; time < timeSteps; time++) {
            float currentWeight = MathF.Exp(currentBonus + keys[time]), pastWeight = MathF.Exp(keys[time]);
            output[time] = (numerator + currentWeight * values[time]) / (denominator + currentWeight);
            numerator = keep * numerator + pastWeight * values[time];
            denominator = keep * denominator + pastWeight;
        }
        return output;
    }

    /// <summary>Retention, recurrent form, one head. queries, keys [time, keySize], values [time, valueSize]. The rotation of queries and keys is left out.</summary>
    /// <param name="queries">Query rows.</param>
    /// <param name="keys">Key rows.</param>
    /// <param name="values">Value rows.</param>
    /// <param name="decay">How much of the past state is kept.</param>
    /// <returns>The retained values.</returns>
    public static Tensor Retention(Tensor queries, Tensor keys, Tensor values, float decay) {
        int timeSteps = queries.Size(0);
        Tensor state = Tensor.Zeros(keys.Size(1), values.Size(1));
        Tensor[] outputs = new Tensor[timeSteps];
        for (int time = 0; time < timeSteps; time++) {
            state = decay * state + keys.Slice(0, time, time + 1).T.MatMul(values.Slice(0, time, time + 1));
            outputs[time] = queries.Slice(0, time, time + 1).MatMul(state);
        }
        return Tensor.Cat(0, outputs);
    }

    /// <summary>mLSTM step. memory [features, features]; normalizer, query, key, value, outputGate [features, 1]; inputGate is the exponential gate, forgetGate the sigmoid gate.</summary>
    /// <param name="memory">Previous memory matrix.</param>
    /// <param name="normalizer">Previous normalizer.</param>
    /// <param name="query">Query at this step.</param>
    /// <param name="key">Key at this step.</param>
    /// <param name="value">Value at this step.</param>
    /// <param name="inputGate">How much new information is written.</param>
    /// <param name="forgetGate">How much of the memory is kept.</param>
    /// <param name="outputGate">Which parts of the result are let out.</param>
    /// <returns>The new memory, normalizer and hidden state.</returns>
    public static (Tensor Memory, Tensor Normalizer, Tensor Hidden) MlstmStep(Tensor memory, Tensor normalizer, Tensor query, Tensor key,
                                                                             Tensor value, float inputGate, float forgetGate, Tensor outputGate) {
        memory = forgetGate * memory + inputGate * value.MatMul(key.T);
        normalizer = forgetGate * normalizer + inputGate * key;
        float denominator = MathF.Max(MathF.Abs(normalizer.T.MatMul(query).Item()), 1f);
        return (memory, normalizer, outputGate * memory.MatMul(query) / denominator);
    }

    /// <summary>Selective scan over a batch, with gradients.</summary>
    /// <param name="input">Tensor shaped [batch, time, channels].</param>
    /// <param name="stepSize">How far each step moves the state, [batch, time, channels].</param>
    /// <param name="decay">Negative rates at which the state fades, [channels, states].</param>
    /// <param name="inputMatrix">How the input enters the state, [batch, time, states].</param>
    /// <param name="outputMatrix">How the state is read, [batch, time, states].</param>
    /// <param name="passThrough">Share of the input added to the output, [channels].</param>
    /// <returns>Tensor shaped [batch, time, channels].</returns>
    public static Tensor SelectiveScan(Tensor input, Tensor stepSize, Tensor decay, Tensor inputMatrix, Tensor outputMatrix, Tensor passThrough) {
        int batch = input.Size(0), timeSteps = input.Size(1);
        Tensor hidden = Tensor.Zeros(batch, decay.Size(0), decay.Size(1));
        Tensor[] outputs = new Tensor[timeSteps];
        for (int time = 0; time < timeSteps; time++) {
            Tensor At(Tensor sequence) => sequence.Slice(1, time, time + 1).Squeeze(1);
            Tensor step = At(stepSize).Unsqueeze(-1);                                          // [batch, channels, 1]
            hidden = (step * decay).Exp() * hidden + step * At(inputMatrix).Unsqueeze(1) * At(input).Unsqueeze(-1);
            outputs[time] = (hidden * At(outputMatrix).Unsqueeze(1)).Sum(-1);
        }
        return Tensor.Stack(1, outputs) + passThrough * input;
    }
}
