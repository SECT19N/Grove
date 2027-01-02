using System.Runtime.InteropServices;
using System.Text;

namespace Grove.IO.Tests;

/// <summary>A value for a hand-written ONNX file.</summary>
/// <param name="Type">Number type of the format: 1 float, 7 whole number, 9 yes or no, 21 and 22 whole numbers with 4 bits.</param>
/// <param name="Shape">Its sizes.</param>
/// <param name="Numbers">Its numbers.</param>
public sealed record OnnxNumbers(int Type, int[] Shape, double[] Numbers) {
    /// <summary>Floats.</summary>
    public static OnnxNumbers Real(int[] shape, params double[] numbers) => new(1, shape, numbers);

    /// <summary>Whole numbers in one dimension.</summary>
    public static OnnxNumbers Whole(params double[] numbers) => new(7, [numbers.Length], numbers);

    /// <summary>The bytes as the format stores them.</summary>
    public byte[] Raw() => Type switch {
        1 => MemoryMarshal.AsBytes(Array.ConvertAll(Numbers, number => (float) number).AsSpan()).ToArray(), 7 => MemoryMarshal.AsBytes(Array.ConvertAll(Numbers, number => (long) number).AsSpan()).ToArray(), 
        3 => Array.ConvertAll(Numbers, number => (byte) (sbyte) number), 21 or 22 => [.. Numbers.Chunk(2).Select(pair => (byte) ((int) pair[0] & 15 | (pair.Length > 1 ? (int) pair[1] & 15 : 0) << 4))], 4 => MemoryMarshal.AsBytes(Array.ConvertAll(Numbers, number => (ushort) number).AsSpan()).ToArray(), 5 => MemoryMarshal.AsBytes(Array.ConvertAll(Numbers, number => (short) number).AsSpan()).ToArray(),
        6 => MemoryMarshal.AsBytes(Array.ConvertAll(Numbers, number => (int) number).AsSpan()).ToArray(), _ => Array.ConvertAll(Numbers, number => (byte) number)
    };
}

/// <summary>Writes small ONNX files by hand, for steps that Grove itself never writes.</summary>
public static class OnnxFiles {
    /// <summary>A field with a whole number.</summary>
    public static byte[] Field(int number, long value) => [.. Number((ulong) number << 3), .. Number((ulong) value)];

    /// <summary>A field with bytes.</summary>
    public static byte[] Field(int number, byte[] content) => [.. Number((ulong) number << 3 | 2), .. Number((ulong) content.Length), .. content];

    /// <summary>A field with a text.</summary>
    public static byte[] Field(int number, string text) => Field(number, Encoding.UTF8.GetBytes(text));

    static byte[] Number(ulong value) => value < 128 ? [(byte) value] : [(byte) (value & 127 | 128), .. Number(value >> 7)];

    /// <summary>A stored value.</summary>
    public static byte[] Constant(string name, OnnxNumbers value) => [.. value.Shape.SelectMany(size => Field(1, size)), .. Field(2, value.Type), .. Field(8, name), .. Field(9, value.Raw())];

    /// <summary>A step. Settings are int, int[], float, float[], string or a stored value.</summary>
    public static byte[] Step(string kind, string[] inputs, string[] outputs, params (string Name, object Value)[] settings) => [
        .. inputs.SelectMany(name => Field(1, name)), .. outputs.SelectMany(name => Field(2, name)), .. Field(4, kind),
        .. settings.SelectMany(setting => Field(5, [.. Field(1, setting.Name), .. setting.Value switch {
            int whole => (byte[]) [.. Field(3, whole), .. Field(20, 2)], int[] wholes => [.. wholes.SelectMany(whole => Field(8, whole)), .. Field(20, 7)],
            float real => [2 << 3 | 5, .. BitConverter.GetBytes(real), .. Field(20, 1)], float[] reals => [.. reals.SelectMany(real => (byte[]) [7 << 3 | 5, .. BitConverter.GetBytes(real)]), .. Field(20, 6)],
            string text => [.. Field(4, text), .. Field(20, 3)], OnnxNumbers value => [.. Field(5, Constant("", value)), .. Field(20, 4)], byte[] graph => [.. Field(6, graph), .. Field(20, 5)], _ => throw new NotSupportedException()
        }]))
    ];

    /// <summary>Makes a step one of ONNX Runtime's own.</summary>
    public static byte[] Own(byte[] step) => [.. step, .. Field(7, "com.microsoft")];

    /// <summary>An input or output. Without a shape, the type is left out too.</summary>
    static byte[] Slot(string name, int type, int[]? shape) => [.. Field(1, name), .. shape is null ? [] : Field(2, Field(1, [.. Field(1, type), .. Field(2, [.. shape.SelectMany(size => Field(1, Field(1, size)))])]))];

    /// <summary>A network for a setting of a step, such as the body of a loop.</summary>
    public static byte[] Graph(byte[][] steps, (string Name, OnnxNumbers Value)[] inputs, string[] outputs, params byte[][] stored) => [
        .. steps.SelectMany(step => Field(1, step)), .. Field(2, "inner"), .. stored.SelectMany(constant => Field(5, constant)),
        .. inputs.SelectMany(input => Field(11, Slot(input.Name, input.Value.Type, input.Value.Shape))), .. outputs.SelectMany(output => Field(12, Slot(output, 0, null)))
    ];

    /// <summary>A whole file.</summary>
    public static byte[] Model(int version, byte[][] steps, (string Name, OnnxNumbers Value)[] inputs, string[] outputs, params byte[][] stored) => [
        .. Field(1, 10), .. Field(8, Field(2, version)), .. Field(8, [.. Field(1, "com.microsoft"), .. Field(2, 1)]), .. Field(7, [
            .. steps.SelectMany(step => Field(1, step)), .. Field(2, "graph"), .. stored.SelectMany(constant => Field(5, constant)),
            .. inputs.SelectMany(input => Field(11, Slot(input.Name, input.Value.Type, input.Value.Shape))), .. outputs.SelectMany(output => Field(12, Slot(output, 0, null)))
        ])
    ];

    /// <summary>A file with one step, whose inputs are called a, b, c and so on. A null input is left out. If they are stored, the file has the unused input z.</summary>
    public static byte[] Single(int version, string kind, OnnxNumbers?[] inputs, bool stores, int outputs, params (string Name, object Value)[] settings) {
        (string Name, OnnxNumbers Value)[] given = [.. inputs.Index().Where(input => input.Item is not null).Select(input => (((char) ('a' + input.Index)).ToString(), input.Item!))];
        string[] results = [.. Enumerable.Range(0, outputs).Select(index => $"out{index}")];
        return Model(version, [Step(kind, [.. inputs.Index().Select(input => input.Item is null ? "" : ((char) ('a' + input.Index)).ToString())], results, settings)], stores ? [("z", OnnxNumbers.Real([1], 0))] : given, results,
                     stores ? [.. given.Select(input => Constant(input.Name, input.Value))] : []);
    }
}
