namespace Grove.Core;

/// <summary>One operation that ran while a trace was on.</summary>
/// <param name="Name">What was calculated. The names are those of ONNX where it has the same operation.</param>
/// <param name="Result">The result.</param>
/// <param name="Inputs">What it was calculated from.</param>
/// <param name="Numbers">Settings such as dimensions and sizes.</param>
/// <param name="Weights">Weights in a small number type, if it used some.</param>
readonly record struct TracedOperation(string Name, Tensor Result, Tensor[] Inputs, int[] Numbers, PackedWeights? Weights = null);

/// <summary>Writes down which operations run on this thread, so that a network can be stored as a list of them.</summary>
static class OperationTrace {
    [ThreadStatic] private static List<TracedOperation>? current;

    /// <summary>Whether operations are being written down. The same steps then also run later with other inputs, so they must not depend on the values.</summary>
    public static bool IsOn => current is not null;

    /// <summary>Runs something and writes down its operations.</summary>
    /// <param name="run">What to run.</param>
    /// <returns>The operations in order.</returns>
    public static List<TracedOperation> Of(Action run) {
        List<TracedOperation>? before = current;
        List<TracedOperation> own = current = [];
        try {
            run();
        } finally {
            current = before;
        }
        return own;
    }

    /// <summary>Runs a part whose steps do not matter, because the whole is written down as one operation.</summary>
    /// <param name="run">What to run.</param>
    /// <returns>Its result.</returns>
    public static Tensor Hidden(Func<Tensor> run) {
        List<TracedOperation>? before = current;
        current = null;
        try {
            return run();
        } finally {
            current = before;
        }
    }

    /// <summary>Writes down an operation if a trace is on.</summary>
    /// <param name="name">What was calculated.</param>
    /// <param name="result">The result.</param>
    /// <param name="input">What it was calculated from.</param>
    /// <param name="numbers">Settings.</param>
    /// <returns>The result.</returns>
    public static Tensor Add(string name, Tensor result, Tensor input, params ReadOnlySpan<int> numbers) {
        current?.Add(new TracedOperation(name, result, [input], numbers.ToArray()));
        return result;
    }

    /// <summary>Writes down an operation with weights in a small number type if a trace is on.</summary>
    public static Tensor Add(string name, Tensor result, Tensor input, PackedWeights weights) {
        current?.Add(new TracedOperation(name, result, [input], [], weights));
        return result;
    }

    /// <summary>Writes down an operation with two inputs if a trace is on.</summary>
    public static Tensor Add(string name, Tensor result, Tensor first, Tensor second, params ReadOnlySpan<int> numbers) {
        current?.Add(new TracedOperation(name, result, [first, second], numbers.ToArray()));
        return result;
    }

    /// <summary>Writes down an operation with any number of inputs if a trace is on.</summary>
    public static Tensor Add(string name, Tensor result, Tensor[] inputs, params ReadOnlySpan<int> numbers) {
        current?.Add(new TracedOperation(name, result, inputs, numbers.ToArray()));
        return result;
    }
}
