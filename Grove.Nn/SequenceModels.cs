using Grove.Core;

namespace Grove.Nn;

public static class SequenceModels {
    /// <summary>
    /// One sequence. input, stepSize [time, channels] (stepSize already softplus-ed); decay [channels, states];
    /// inputMatrix, outputMatrix [time, states]; passThrough [channels].
    /// </summary>
    public static float[,] SelectiveScan(float[,] input, float[,] stepSize, float[,] decay,
                                         float[,] inputMatrix, float[,] outputMatrix, float[] passThrough) {
        int timeSteps = input.GetLength(0), channels = input.GetLength(1), states = decay.GetLength(1);
        var hidden = new float[channels, states];
        var output = new float[timeSteps, channels];
        for (int time = 0; time < timeSteps; time++)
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
        return output;
    }

    /// <summary>RWKV v4 recurrence for one channel, with a decay above 0 and a bonus for the current token. Large keys can overflow the exps.</summary>
    public static float[] Wkv(float[] keys, float[] values, float decay, float currentBonus) {
        int timeSteps = keys.Length;
        var output = new float[timeSteps];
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
    public static Tensor Retention(Tensor queries, Tensor keys, Tensor values, float decay) {
        int timeSteps = queries.Size(0);
        var state = Tensor.Zeros(keys.Size(1), values.Size(1));
        var outputs = new Tensor[timeSteps];
        for (int time = 0; time < timeSteps; time++) {
            state = decay * state + keys.Slice(0, time, time + 1).T.MatMul(values.Slice(0, time, time + 1));
            outputs[time] = queries.Slice(0, time, time + 1).MatMul(state);
        }
        return Tensor.Cat(0, outputs);
    }

    /// <summary>
    /// mLSTM step. memory [features, features]; normalizer, query, key, value, outputGate [features, 1];
    /// inputGate is the exponential gate, forgetGate the sigmoid gate.
    /// </summary>
    public static (Tensor Memory, Tensor Normalizer, Tensor Hidden) MlstmStep(Tensor memory, Tensor normalizer, Tensor query, Tensor key,
                                                                             Tensor value, float inputGate, float forgetGate, Tensor outputGate) {
        memory = forgetGate * memory + inputGate * value.MatMul(key.T);
        normalizer = forgetGate * normalizer + inputGate * key;
        float denominator = MathF.Max(MathF.Abs(normalizer.T.MatMul(query).Item()), 1f);
        return (memory, normalizer, outputGate * memory.MatMul(query) / denominator);
    }
}
