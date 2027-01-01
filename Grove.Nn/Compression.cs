using Grove.Core;

namespace Grove.Nn;

/// <summary>Makes trained models smaller by storing their weights in other number types.</summary>
/// <remarks>Use it after training, to save memory and often time. <c>Int8</c> is the safe choice. Always measure the result on test data again. More in the <see href="https://sect19n.github.io/Grove/guides/smaller-models.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/NetworkExamples.cs" region="Compression" /></example>
public static class Compression {
    [ThreadStatic]
    private static NumberType? typeOfNew;

    [ThreadStatic]
    private static bool leavesEmpty;

    /// <summary>Whether new weights are replaced at once, so that random starting values would be a waste of time and memory.</summary>
    internal static bool LeavesEmpty => leavesEmpty;

    /// <summary>Type in which new weights are kept at once, or null for the usual floats.</summary>
    internal static NumberType? TypeOfNew => typeOfNew;

    /// <summary>Whether a weight is large enough to be packed.</summary>
    internal static bool CanPack(Parameter weight) => weight.Shape.Count(size => size > 1) > 1;

    /// <summary>Creates a network that gets all its weights from a file afterwards. They start as zeros and are packed one by one, so that the network never is in memory with 32 bits.</summary>
    /// <param name="type">Type for the large weights, or null for 32-bit floats.</param>
    /// <param name="choose">Gets the name of a weight and tells whether it may be packed.</param>
    /// <param name="create">Creates and builds the network.</param>
    /// <returns>The network.</returns>
    internal static TModule CreateEmpty<TModule>(NumberType? type, Func<string, bool> choose, Func<TModule> create) where TModule : Module {
        TModule model;
        (NumberType?, bool) before = (typeOfNew, leavesEmpty);
        (typeOfNew, leavesEmpty) = (type is NumberType.Float32 ? null : type, true);
        try {
            model = create();
        } finally {
            (typeOfNew, leavesEmpty) = before;
        }
        if (type is null or NumberType.Float32) {
            return model;
        }
        // The names are only known now. Weights that must stay exact are few and small.
        model.Quantize(name => choose(name) ? type.Value : NumberType.Float32);
        foreach (Parameter weight in model.Parameters().Where(weight => weight.Packed is null)) {
            weight.IsTrainable = true;
        }
        return model;
    }

    /// <summary>Stores each chosen weight in the type you name for it. The model can then no longer be trained, except for adapters and the weights that stay 32-bit floats.</summary>
    /// <param name="model">Trained model. A new model must be built or loaded first.</param>
    /// <param name="choose">Gets the full name of a weight and returns its new type. Biases and the weights of normalization layers are few and important, so they are not asked about.</param>
    public static void Quantize(this Module model, Func<string, NumberType> choose) {
        (string Name, Parameter Value)[] weights = [.. model.NamedParameters().Where(entry => CanPack(entry.Value))];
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
