using Grove.Core;
using Grove.Nn;

namespace Grove.IO;

/// <summary>ONNX Runtime's own operations, which are not part of the ONNX standard. To add one, add it to the list with all of its settings, so that a setting Grove does not know is refused.</summary>
/// <remarks>They are described in <see href="https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md"/>.</remarks>
static class OnnxRuntimeOperations {
    const string Domain = "com.microsoft";

    readonly record struct Entry(string[] Settings, Func<OnnxStep, OnnxOperation> Create);

    /// <summary>Makes the calculation for a step, or returns null if it is none of these operations.</summary>
    public static OnnxOperation? Find(OnnxStep step) {
        // ONNX Runtime writes this one as if it belonged to the standard.
        if (step.Domain is not Domain && !(step.Domain is "" && step.Kind is "SimplifiedLayerNormalization") || !All.TryGetValue(step.Kind, out Entry entry)) {
            return null;
        }
        return step.Settings.Keys.FirstOrDefault(name => !entry.Settings.Contains(name)) is string unknown ? throw new NotSupportedException($"the setting {unknown}") : entry.Create(step);
    }

    static readonly Dictionary<string, Entry> All = new() {
        // Weights with few bits
        ["MatMulNBits"] = new(["K", "N", "block_size", "bits", "accuracy_level", "weight_prepacked", "activation"], OnnxBlocks.Multiply),
        ["GatherBlockQuantized"] = new(["bits", "block_size", "gather_axis", "quantize_axis"], OnnxBlocks.Gather),

        // Attention
        ["GroupQueryAttention"] = new(["num_heads", "kv_num_heads", "do_rotary", "rotary_interleaved", "local_window_size", "scale", "softcap", "smooth_softmax", "qk_output", "causal", "sliding_window_cache", "kv_cache_bit_width"], OnnxAttention.Grouped),
        ["MultiHeadAttention"] = new(["num_heads", "mask_filter_value", "scale", "unidirectional"], OnnxAttention.MultiHead),
        ["RotaryEmbedding"] = new(["interleaved", "num_heads", "rotary_embedding_dim", "scale", "is_packed_batching"], OnnxAttention.Rotate),

        // Norms, also joined with the sum before them
        ["SimplifiedLayerNormalization"] = new(["axis", "epsilon", "stash_type"], step => OnlyFirst(step, inputs => [new OnnxValue(Rms(inputs[0]!.Tensor, step.Whole("axis", -1), inputs[1]!.Tensor, step.Real("epsilon", 1e-5f)))])),
        ["SkipSimplifiedLayerNormalization"] = new(["epsilon"], step => AfterSum(step, 3, (sum, inputs) => Rms(sum, -1, inputs[2]!.Tensor, step.Real("epsilon", 1e-12f)))),
        ["SkipLayerNormalization"] = new(["epsilon"], step => AfterSum(step, 4, (sum, inputs) => {
            Tensor centered = sum - sum.Mean(-1, true);
            Tensor normed = centered / (centered.Square().Mean(-1, true) + step.Real("epsilon", 1e-12f)).Sqrt() * inputs[2]!.Tensor;
            return inputs.ElementAtOrDefault(3) is OnnxValue shift ? normed + shift.Tensor : normed;
        })),

        // Activations and products
        ["Gelu"] = new([], _ => inputs => [new OnnxValue(Activations.Gelu(inputs[0]!.Tensor))]),
        ["BiasGelu"] = new([], _ => inputs => [new OnnxValue(Activations.Gelu(inputs[0]!.Tensor + inputs[1]!.Tensor))]),
        ["FastGelu"] = new([], _ => inputs => [new OnnxValue(Activations.GeluTanh(inputs.ElementAtOrDefault(1) is OnnxValue shift ? inputs[0]!.Tensor + shift.Tensor : inputs[0]!.Tensor))]),
        ["QuickGelu"] = new(["alpha"], step => inputs => [new OnnxValue(inputs[0]!.Tensor * (inputs[0]!.Tensor * step.Real("alpha", 1.702f)).Sigmoid())]),
        ["FusedMatMul"] = new(["alpha", "transA", "transB", "transBatchA", "transBatchB"], step => step.Whole("transBatchA", 0) is 1 || step.Whole("transBatchB", 0) is 1 ? throw new NotSupportedException("transBatchA or transBatchB") : inputs => {
            Tensor a = Turned(inputs[0]!.Tensor, "transA"), b = Turned(inputs[1]!.Tensor, "transB");
            return [new OnnxValue(OnnxOperations.Multiply(a, b) * step.Real("alpha", 1))];

            Tensor Turned(Tensor value, string setting) => step.Whole(setting, 0) is 1 && value.Rank > 1 ? value.T : value;
        }),

        // Numbers with 8 bits
        ["QuantizeLinear"] = new(["axis", "block_size"], OnnxRounding.Quantize), ["DequantizeLinear"] = new(["axis", "block_size"], OnnxRounding.Dequantize),
        ["MatMulIntegerToFloat"] = new([], _ => OnnxRounding.MultiplyToReal), ["DynamicQuantizeMatMul"] = new([], _ => OnnxRounding.RoundAndMultiply),
        ["QLinearAdd"] = new([], _ => inputs => OnnxRounding.InReal(inputs, [0, 3], 6, values => values[0] + values[1])), ["QLinearMul"] = new([], _ => inputs => OnnxRounding.InReal(inputs, [0, 3], 6, values => values[0] * values[1])),
        ["QLinearSigmoid"] = new([], _ => inputs => OnnxRounding.InReal(inputs, [0], 3, values => values[0].Sigmoid())),
        ["QLinearConcat"] = new(["axis"], step => inputs => OnnxRounding.InReal(inputs, [.. Enumerable.Range(0, (inputs.Length - 2) / 3).Select(part => 2 + 3 * part)], 0, values => Tensor.Cat(OnnxOperations.Dim(step.Whole("axis", 0), values[0].Rank), values))),
        ["QLinearGlobalAveragePool"] = new(["channels_last"], step => ChannelsFirst(step, inputs => OnnxRounding.InReal(inputs, [0], 3, values => values[0].Mean([.. Enumerable.Range(2, values[0].Rank - 2)], true)))),
        ["QLinearAveragePool"] = new(["auto_pad", "ceil_mode", "channels_last", "count_include_pad", "kernel_shape", "pads", "strides"], step => {
            OnnxOperation pool = OnnxOperations.AveragePool(step);
            return ChannelsFirst(step, inputs => OnnxRounding.InReal(inputs, [0], 3, values => pool([new OnnxValue(values[0])])[0].Tensor));
        })
    };

    static OnnxOperation ChannelsFirst(OnnxStep step, OnnxOperation run) => step.Whole("channels_last", 0) is 1 ? throw new NotSupportedException("channels_last") : run;

    static OnnxOperation OnlyFirst(OnnxStep step, OnnxOperation run) => step.Uses(1) || step.Uses(2) ? throw new NotSupportedException("more than one output") : run;

    /// <summary>Adds the first two inputs, and a third if there is one, before a norm. The sum can be an output too.</summary>
    static OnnxOperation AfterSum(OnnxStep step, int third, Func<Tensor, OnnxValue?[], Tensor> norm) => OnlyFirst(step, inputs => {
        Tensor sum = inputs[0]!.Tensor + inputs[1]!.Tensor;
        sum = inputs.ElementAtOrDefault(third) is OnnxValue more ? sum + more.Tensor : sum;
        OnnxValue own = new(sum);
        return [new OnnxValue(norm(sum, inputs)), own, own, own];
    });

    /// <summary>Divides by the usual size of the numbers, without moving them.</summary>
    static Tensor Rms(Tensor value, int axis, Tensor scale, float epsilon) {
        int[] axes = [.. Enumerable.Range(0, value.Rank).Skip(OnnxOperations.Dim(axis, value.Rank))];
        return value / (value.Square().Mean(axes, true) + epsilon).Sqrt() * scale;
    }
}
