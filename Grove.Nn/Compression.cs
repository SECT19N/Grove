using Grove.Core;

namespace Grove.Nn;

/// <summary>Makes trained models smaller by storing their weights in other number types.</summary>
/// <remarks>Use it after training, to save memory and often time. <c>Int8</c> is the safe choice. Always measure the result on test data again. More in the <see href="https://sect19n.github.io/Grove/guides/smaller-models.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Compression" /></example>
public static class Compression {
    /// <summary>Stores each chosen weight in the type you name for it. The model can then no longer be trained, except for adapters and the weights that stay 32-bit floats.</summary>
    /// <param name="model">Trained model. A new model must be built or loaded first.</param>
    /// <param name="choose">Gets the full name of a weight and returns its new type. Biases and the weights of normalization layers are few and important, so they are not asked about.</param>
    public static void Quantize(this Module model, Func<string, NumberType> choose) {
        (string Name, Parameter Value)[] weights = [.. model.NamedParameters().Where(entry => entry.Value.Shape.Count(size => size > 1) > 1)];
        if (weights.Length is 0) {
            throw new InvalidOperationException("The model has no weights yet. Call model.Build(sampleInput) first.");
        }
        foreach ((string name, Parameter parameter) in weights) {
            NumberType type = choose(name);
            if (type == (parameter.Packed?.Type ?? NumberType.Float32)) {
                continue;
            }
            parameter.Packed = type is NumberType.Float32 ? null : PackedWeights.Pack(parameter.Value, type, parameter.OutputsLast);
        }
    }

    /// <summary>Stores all weights in one type.</summary>
    /// <param name="model">Trained model. A new model must be built or loaded first.</param>
    /// <param name="type">The new type.</param>
    public static void Quantize(this Module model, NumberType type) => model.Quantize(_ => type);

    /// <summary>Memory used by all weights and buffers, in bytes.</summary>
    /// <param name="model">The model.</param>
    /// <returns>The number of bytes.</returns>
    public static long ByteCount(this Module model) => model.Parameters().Sum(parameter => parameter.ByteCount) + model.NamedBuffers().Sum(entry => 4L * entry.Value.Value.Shape.Aggregate(1L, (product, size) => product * size));
}
