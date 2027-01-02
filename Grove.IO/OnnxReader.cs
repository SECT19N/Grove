using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Grove.IO;

/// <summary>What kind of numbers a value holds.</summary>
enum OnnxKind { Real, Whole, Truth }

/// <summary>A fixed value in a file, with its numbers either as floats or as whole numbers.</summary>
sealed record OnnxConstant(string Name, OnnxKind Kind, int[] Shape, float[]? Reals, long[]? Wholes) {
    /// <summary>Number type of the format, such as 2 for 8 bits without a sign.</summary>
    public int Type { get; init; }

    /// <summary>Numbers of 8 bits as they are in the file, or of 4 bits with a byte for each. Then there are no <see cref="Wholes"/>, which would take eight times the memory.</summary>
    public byte[]? Codes { get; init; }

    /// <summary>The value for calculations. Only for whole numbers.</summary>
    public OnnxValue ToValue() => Codes is not null ? new OnnxValue(Codes, Shape, Type is OnnxReader.SignedByte or OnnxReader.SignedHalf) { Bits = Type is OnnxReader.UnsignedHalf or OnnxReader.SignedHalf ? 4 : 8 } : new OnnxValue(Wholes!, Shape, Kind) { Type = Type };
}

/// <summary>An input or output of a file. Sizes that can vary are null, and so is the shape if the file does not tell it.</summary>
sealed record OnnxDescription(string Name, OnnxKind Kind, int?[]? Shape) {
    /// <summary>Number type of the format, or 0 if the file does not say.</summary>
    public int Type { get; init; }
}

/// <summary>One step of a file.</summary>
sealed record OnnxStep(string Kind, string Domain, string[] Inputs, string[] Outputs, IReadOnlyDictionary<string, object> Settings) {
    public bool Has(string setting) => Settings.ContainsKey(setting);

    public int Whole(string setting, int usual) => Settings.TryGetValue(setting, out object? value) && value is long number ? checked((int) number) : usual;

    public int[]? Wholes(string setting) => Settings.TryGetValue(setting, out object? value) && value is long[] numbers ? Array.ConvertAll(numbers, number => checked((int) number)) : null;

    public float Real(string setting, float usual) => Settings.TryGetValue(setting, out object? value) && value is float number ? number : usual;

    public string Text(string setting, string usual) => Settings.TryGetValue(setting, out object? value) && value is byte[] text ? Encoding.UTF8.GetString(text) : usual;

    /// <summary>Whether the file uses an output. Unused ones are left out or have no name.</summary>
    public bool Uses(int output) => output < Outputs.Length && Outputs[output].Length > 0;
}

/// <summary>A network in a file, or inside one of its steps.</summary>
sealed class OnnxGraph {
    public List<OnnxStep> Steps { get; } = [];

    public List<OnnxConstant> Constants { get; } = [];

    public List<OnnxDescription> Inputs { get; } = [];

    public List<OnnxDescription> Outputs { get; } = [];

    /// <summary>All steps, also those of the networks inside.</summary>
    public IEnumerable<OnnxStep> AllSteps => Steps.SelectMany(step => step.Settings.Values.OfType<OnnxGraph>().SelectMany(inner => inner.AllSteps).Prepend(step));
}

/// <summary>Takes an ONNX file apart. It is a tree of messages in the format of Protocol Buffers: numbered fields, each a number or some bytes.</summary>
sealed class OnnxReader {
    const int Varint = 0, EightBytes = 1, Bytes = 2, FourBytes = 5;

    /// <summary>Number types of the format of whole numbers with 8 and 16 bits, and the usual one with 32.</summary>
    public const int UnsignedByte = 2, SignedByte = 3, UnsignedShort = 4, SignedShort = 5, SignedInteger = 6;

    /// <summary>Number types of whole numbers with 4 bits. A byte of the file holds two of them.</summary>
    public const int UnsignedHalf = 21, SignedHalf = 22;

    private readonly string folder;

    private OnnxReader(string folder) => this.folder = folder;

    /// <summary>The network.</summary>
    public OnnxGraph Graph { get; private set; } = new();

    /// <summary>Version of the operations. What some of them mean has changed over the years.</summary>
    public int OperationSet { get; private set; }

    public static OnnxReader Read(string path) {
        OnnxReader reader = new(Path.GetDirectoryName(Path.GetFullPath(path))!);
        try {
            reader.ReadModel(File.ReadAllBytes(path));
        } catch (Exception error) when (error is IndexOutOfRangeException or ArgumentException or OverflowException or FormatException) {
            throw new InvalidDataException($"{path} is not an ONNX file, or it is damaged: {error.Message}", error);
        }
        return reader;
    }

    /// <summary>One field: a number, or the bytes of a text, a list or another message.</summary>
    private readonly record struct Field(int Number, int Form, long Value, ReadOnlyMemory<byte> Content) {
        public string Text => Encoding.UTF8.GetString(Content.Span);

        /// <summary>Whole numbers can be written one by one or together.</summary>
        public IEnumerable<long> Numbers() {
            if (Form is Varint) {
                yield return Value;
                yield break;
            }
            for (int position = 0; position < Content.Length;) {
                yield return Next(Content.Span, ref position);
            }
        }

        /// <summary>Floats too.</summary>
        public float[] Floats() => Form is FourBytes ? [BitConverter.Int32BitsToSingle((int) Value)] : MemoryMarshal.Cast<byte, float>(Content.Span).ToArray();
    }

    private static List<Field> Fields(ReadOnlyMemory<byte> content) {
        List<Field> fields = [];
        for (int position = 0; position < content.Length;) {
            long key = Next(content.Span, ref position);
            int number = (int) (key >> 3), form = (int) (key & 7);
            switch (form) {
                case Varint:
                    fields.Add(new Field(number, form, Next(content.Span, ref position), default));
                    break;
                case FourBytes:
                    fields.Add(new Field(number, form, BinaryPrimitives.ReadInt32LittleEndian(content.Span[position..]), default));
                    position += 4;
                    break;
                case EightBytes:
                    fields.Add(new Field(number, form, BinaryPrimitives.ReadInt64LittleEndian(content.Span[position..]), default));
                    position += 8;
                    break;
                case Bytes:
                    int length = checked((int) Next(content.Span, ref position));
                    fields.Add(new Field(number, form, 0, content.Slice(position, length)));
                    position += length;
                    break;
                default:
                    throw new FormatException($"There is no field of the form {form}.");
            }
        }
        return fields;
    }

    /// <summary>Seven bits in each byte, the lowest first. The highest bit says that more follow.</summary>
    static long Next(ReadOnlySpan<byte> bytes, ref int position) {
        long value = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            byte own = bytes[position++];
            value |= (long) (own & 127) << shift;
            if (own < 128) {
                return value;
            }
        }
        throw new FormatException("A number is too long.");
    }

    private void ReadModel(byte[] content) {
        const int OperationSets = 8, GraphPart = 7;
        ReadOnlyMemory<byte>? graph = null;
        foreach (Field field in Fields(content)) {
            if (field is { Number: OperationSets, Form: Bytes }) {
                List<Field> own = Fields(field.Content);
                if (own.Find(part => part.Number is 1).Text is "" or "ai.onnx") {
                    OperationSet = (int) own.Find(part => part.Number is 2).Value;
                }
            } else if (field is { Number: GraphPart, Form: Bytes }) {
                graph = field.Content;
            }
        }
        if (graph is null || OperationSet is 0) {
            throw new FormatException("It has no network.");
        }
        Graph = ReadGraph(graph.Value);
    }

    private OnnxGraph ReadGraph(ReadOnlyMemory<byte> content) {
        const int Step = 1, Constant = 5, Input = 11, Output = 12, Sparse = 15;
        OnnxGraph graph = new();
        foreach (Field field in Fields(content)) {
            switch (field.Number) {
                case Step:
                    graph.Steps.Add(ReadStep(field.Content));
                    break;
                case Constant:
                    graph.Constants.Add(ReadConstant(field.Content));
                    break;
                case Input:
                    graph.Inputs.Add(ReadDescription(field.Content));
                    break;
                case Output:
                    graph.Outputs.Add(ReadDescription(field.Content));
                    break;
                case Sparse:
                    throw new NotSupportedException("The file holds weights that list only their non-zero numbers (sparse_initializer), which Grove cannot read.");
            }
        }
        // Old files also list their weights as inputs.
        HashSet<string> stored = [.. graph.Constants.Select(constant => constant.Name)];
        graph.Inputs.RemoveAll(input => stored.Contains(input.Name));
        return graph;
    }

    private OnnxStep ReadStep(ReadOnlyMemory<byte> content) {
        List<string> inputs = [], outputs = [];
        Dictionary<string, object> settings = [];
        string kind = "", domain = "";
        foreach (Field field in Fields(content)) {
            switch (field.Number) {
                case 1:
                    inputs.Add(field.Text);
                    break;
                case 2:
                    outputs.Add(field.Text);
                    break;
                case 4:
                    kind = field.Text;
                    break;
                case 5:
                    (string name, object value) = ReadSetting(field.Content);
                    settings[name] = value;
                    break;
                case 7:
                    domain = field.Text;
                    break;
            }
        }
        return new OnnxStep(kind, domain is "ai.onnx" ? "" : domain, [.. inputs], [.. outputs], settings);
    }

    private (string Name, object Value) ReadSetting(ReadOnlyMemory<byte> content) {
        const int Real = 1, Whole = 2, Text = 3, Constant = 4, Network = 5, Reals = 6, Wholes = 7;
        List<Field> fields = Fields(content);
        // Numbers that are 0 can be missing in the file, so the kind decides and not what is there. Very old files leave out the kind.
        int kind = (int) fields.Find(field => field.Number is 20).Value;
        kind = kind is not 0 ? kind : fields.Select(field => field.Number switch { 2 => Real, 3 => Whole, 4 => Text, 5 => Constant, 6 => Network, 7 => Reals, 8 => Wholes, _ => 0 }).Max();
        Field Of(int number) => fields.Find(field => field.Number == number);
        return (Of(1).Text, kind switch {
            Real => BitConverter.Int32BitsToSingle((int) Of(2).Value), Whole => Of(3).Value, Text => Of(4).Content.ToArray(), Constant => ReadConstant(Of(5).Content), Network => ReadGraph(Of(6).Content),
            Reals => fields.Where(field => field.Number is 7).SelectMany(field => field.Floats()).ToArray(), Wholes => fields.Where(field => field.Number is 8).SelectMany(field => field.Numbers()).ToArray(),
            _ => new NotSupportedException()                         // such as a list of texts. The step that has it is refused by name.
        });
    }

    private static OnnxDescription ReadDescription(ReadOnlyMemory<byte> content) {
        List<Field> fields = Fields(content);
        List<Field> type = Fields(Fields(fields.Find(field => field.Number is 2).Content).Find(field => field.Number is 1).Content);
        Field shape = type.Find(field => field.Number is 2);
        int element = (int) type.Find(field => field.Number is 1).Value;
        return new OnnxDescription(fields.Find(field => field.Number is 1).Text, element is 0 ? OnnxKind.Real : KindOf(element),
                                   shape.Number is 0 ? null : [.. Fields(shape.Content).Select(size => Fields(size.Content).Find(part => part.Number is 1) is { Number: 1 } known ? (int?) known.Value : null)]) { Type = element };
    }

    /// <summary>Kind of numbers for a number type of the format.</summary>
    public static OnnxKind KindOf(int type) => type switch {
        1 or 10 or 11 or 16 => OnnxKind.Real, 2 or 3 or 4 or 5 or 6 or 7 or 12 or 13 or UnsignedHalf or SignedHalf => OnnxKind.Whole, 9 => OnnxKind.Truth,
        8 => throw new NotSupportedException("The file works with texts, which Grove cannot do."), _ => throw new NotSupportedException($"The file has numbers of the type {type}, which Grove does not know.")
    };

    private OnnxConstant ReadConstant(ReadOnlyMemory<byte> content) {
        List<Field> fields = Fields(content);
        int[] shape = [.. fields.Where(field => field.Number is 1).SelectMany(field => field.Numbers()).Select(size => checked((int) size))];
        int type = (int) fields.Find(field => field.Number is 2).Value, count = shape.Aggregate(1, (all, size) => checked(all * size));
        string name = fields.Find(field => field.Number is 8).Text;
        OnnxKind kind = KindOf(type);
        ReadOnlyMemory<byte>? raw = fields.Find(field => field.Number is 9) is { Number: 9 } inside ? inside.Content : fields.Find(field => field.Number is 14).Value is 1 ? ReadSide(fields) : (ReadOnlyMemory<byte>?) null;
        float[]? reals = null;
        long[]? wholes = null;
        byte[]? codes = null;
        if (raw is ReadOnlyMemory<byte> bytes) {
            ReadOnlySpan<byte> span = bytes.Span;
            switch (type) {
                case 1: reals = MemoryMarshal.Cast<byte, float>(span).ToArray(); break;
                case 10: reals = Reals<Half>(span, value => (float) value); break;
                case 11: reals = Reals<double>(span, value => (float) value); break;
                case 16: reals = Reals<ushort>(span, value => BitConverter.Int32BitsToSingle(value << 16)); break;
                case UnsignedByte or SignedByte: codes = span.ToArray(); break;
                case UnsignedHalf or SignedHalf: codes = Halves(span, count, type is SignedHalf); break;
                case 9: wholes = Convert<byte, long>(span, value => value); break;
                case 4: wholes = Convert<ushort, long>(span, value => value); break;
                case 5: wholes = Convert<short, long>(span, value => value); break;
                case 6: wholes = Convert<int, long>(span, value => value); break;
                case 12: wholes = Convert<uint, long>(span, value => value); break;
                default: wholes = MemoryMarshal.Cast<byte, long>(span).ToArray(); break;
            }
        } else if (kind is OnnxKind.Real) {
            reals = type switch {
                1 => [.. fields.Where(field => field.Number is 4).SelectMany(field => field.Floats())],
                11 => [.. fields.Where(field => field.Number is 10).SelectMany(field => field.Form is EightBytes ? [BitConverter.Int64BitsToDouble(field.Value)] : MemoryMarshal.Cast<byte, double>(field.Content.Span).ToArray()).Select(value => (float) value)],
                10 => [.. Small().Select(value => (float) BitConverter.UInt16BitsToHalf((ushort) value))], _ => [.. Small().Select(value => BitConverter.Int32BitsToSingle((int) value << 16))]
            };
        } else if (type is UnsignedByte or SignedByte) {
            codes = [.. Small().Select(value => (byte) value)];
        } else if (type is UnsignedHalf or SignedHalf) {
            codes = Halves([.. Small().Select(value => (byte) value)], count, type is SignedHalf);
        } else {
            wholes = [.. type is 7 or 12 or 13 ? fields.Where(field => field.Number is 7 or 11).SelectMany(field => field.Numbers()) : Small()];
        }
        return (reals?.Length ?? wholes?.Length ?? codes!.Length) == count ? new OnnxConstant(name, kind, shape, reals, wholes) { Type = type, Codes = codes } : throw new FormatException($"The value '{name}' has not as many numbers as its shape says.");

        IEnumerable<long> Small() => fields.Where(field => field.Number is 5).SelectMany(field => field.Numbers());
        static float[] Reals<TNumber>(ReadOnlySpan<byte> bytes, Converter<TNumber, float> convert) where TNumber : struct => Convert<TNumber, float>(bytes, convert);
    }

    /// <summary>Takes pairs of 4-bit numbers apart. The first is in the lower half. Signed ones get their usual bits.</summary>
    static byte[] Halves(ReadOnlySpan<byte> pairs, int count, bool isSigned) {
        if (pairs.Length != (count + 1) / 2) {
            throw new FormatException("A value with 4 bits has not as many numbers as its shape says.");
        }
        byte[] codes = new byte[count];
        for (int i = 0; i < count; i++) {
            int code = pairs[i / 2] >> 4 * (i % 2) & 15;
            codes[i] = (byte) (isSigned && code > 7 ? code - 16 : code);
        }
        return codes;
    }

    static TResult[] Convert<TNumber, TResult>(ReadOnlySpan<byte> bytes, Converter<TNumber, TResult> convert) where TNumber : struct => Array.ConvertAll(MemoryMarshal.Cast<byte, TNumber>(bytes).ToArray(), convert);

    /// <summary>Large networks keep their weights in a second file next to the first one.</summary>
    private ReadOnlyMemory<byte> ReadSide(List<Field> fields) {
        Dictionary<string, string> place = fields.Where(field => field.Number is 13).Select(field => Fields(field.Content)).ToDictionary(entry => entry.Find(part => part.Number is 1).Text, entry => entry.Find(part => part.Number is 2).Text);
        string name = place.GetValueOrDefault("location") ?? "";
        string path = Path.GetFullPath(Path.Combine(folder, name));
        // A file from the internet must not be able to read others on this computer.
        if (name.Length is 0 || Path.IsPathRooted(name) || !path.StartsWith(Path.TrimEndingDirectorySeparator(folder) + Path.DirectorySeparatorChar, StringComparison.Ordinal)) {
            throw new FormatException($"Its weights are said to be outside its folder: '{name}'.");
        }
        long offset = place.TryGetValue("offset", out string? start) ? long.Parse(start) : 0;
        using FileStream file = File.Exists(path) ? File.OpenRead(path) : throw new FileNotFoundException($"The weights are in a second file, '{name}', which must be in the same folder.", path);
        byte[] content = new byte[checked((int) (place.TryGetValue("length", out string? length) ? long.Parse(length) : file.Length - offset))];
        if (offset < 0 || offset + content.Length > file.Length) {
            throw new FormatException($"'{name}' is too short.");
        }
        file.Position = offset;
        file.ReadExactly(content);
        return content;
    }
}
