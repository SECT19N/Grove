using System.Buffers.Binary;
using System.Text;
using Grove.Core;

namespace Grove.IO;

/// <summary>A weight in a GGUF file.</summary>
/// <param name="Name">Name in the file, such as "blk.0.attn_q.weight".</param>
/// <param name="Shape">Size of each dimension, in the usual order: rows before columns.</param>
/// <param name="Type">Number type in the file, such as "Q4_K".</param>
public sealed record GgufTensor(string Name, int[] Shape, string Type) {
    /// <summary>Where the numbers start in the file.</summary>
    internal long Start { get; init; }

    /// <summary>Length of the numbers in bytes.</summary>
    internal long Size { get; init; }
}

/// <summary>Reads GGUF files, the format of llama.cpp for language models. Weights are converted to 32-bit floats one at a time, so large files do not have to fit into memory twice.</summary>
/// <remarks>Use it to look into a file of llama.cpp. To run its model, use <c>LanguageModel.LoadGguf</c>. More in the <see href="https://sect19n.github.io/Grove/guides/language.html">guide</see>.</remarks>
public sealed class GgufFile : IDisposable {
    const uint Magic = 0x46554747;
    const int LongestText = 1 << 26;

    private readonly FileStream file;
    private readonly Dictionary<string, GgufTensor> tensors = [];
    private readonly Dictionary<string, object> metadata = [];

    /// <summary>Opens a file and reads its list of contents.</summary>
    /// <param name="path">File to read.</param>
    public GgufFile(string path) {
        file = File.OpenRead(path);
        try {
            using BinaryReader reader = new(file, Encoding.UTF8, leaveOpen: true);
            ReadHeader(reader);
        } catch (Exception error) when (error is EndOfStreamException or FormatException or OverflowException or ArgumentException) {
            file.Dispose();
            throw new InvalidDataException($"{path} is not a valid GGUF file: {error.Message}", error);
        } catch {
            file.Dispose();
            throw;
        }
    }

    /// <summary>Settings of the model and its tokenizer. Values are numbers, true or false, text, or arrays of these.</summary>
    public IReadOnlyDictionary<string, object> Metadata => metadata;

    /// <summary>The weights by name.</summary>
    public IReadOnlyDictionary<string, GgufTensor> Tensors => tensors;

    /// <inheritdoc/>
    public void Dispose() => file.Dispose();

    /// <summary>Reads one weight.</summary>
    /// <param name="name">Name in the file.</param>
    /// <returns>The weight as 32-bit floats.</returns>
    public Tensor Load(string name) => Load(Find(name));

    /// <summary>Reads one part of a weight that holds several of the same shape. Files of models with experts keep those of all experts together.</summary>
    /// <param name="name">Name in the file.</param>
    /// <param name="index">Place along the first dimension.</param>
    /// <returns>The part as 32-bit floats, without the first dimension.</returns>
    public Tensor LoadPart(string name, int index) {
        GgufTensor whole = Find(name);
        if (whole.Shape.Length < 2) {
            throw new ArgumentException($"'{name}' has only one dimension, so it has no parts.", nameof(name));
        }
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, whole.Shape[0]);
        // Packed numbers never reach over the end of a row, so each part has its own bytes.
        long size = whole.Size / whole.Shape[0];
        return Load(whole with { Shape = whole.Shape[1..], Start = whole.Start + index * size, Size = size });
    }

    private GgufTensor Find(string name) => tensors.TryGetValue(name, out GgufTensor? tensor) ? tensor : throw new ArgumentException($"The file has no weight called '{name}'.", nameof(name));

    private Tensor Load(GgufTensor tensor) {
        Format format = Format.Of(tensor);
        byte[] bytes = new byte[tensor.Size];
        file.Position = tensor.Start;
        file.ReadExactly(bytes);
        if (format.BlockLength is 1) {
            return Tensor.FromArray(NumberFormat.ToFloats(bytes, tensor.Type), tensor.Shape);
        }
        float[] values = new float[tensor.Size / format.BlockBytes * format.BlockLength];
        Parallel.For(0, values.Length / format.BlockLength, block => {
            ReadOnlySpan<byte> source = bytes.AsSpan(block * format.BlockBytes, format.BlockBytes);
            Span<float> target = values.AsSpan(block * format.BlockLength, format.BlockLength);
            switch (tensor.Type) {
                case "Q8_0": ReadQ8(source, target); break;
                case "Q4_0" or "Q4_1" or "Q5_0" or "Q5_1": ReadSmall(source, target, hasFifthBit: tensor.Type[1] is '5', hasLowest: tensor.Type[^1] is '1'); break;
                case "Q6_K": ReadQ6K(source, target); break;
                default: ReadGroups(source, target, hasFifthBit: tensor.Type is "Q5_K"); break;
            }
        });
        return Tensor.FromArray(values, tensor.Shape);
    }

    /// <summary>Reads all weights at once, for example for <see cref="WeightMap"/>.</summary>
    /// <returns>Weights by name.</returns>
    public Dictionary<string, Tensor> LoadAll() => tensors.Keys.ToDictionary(name => name, Load);

    /// <summary>How numbers of a type lie in the file.</summary>
    readonly record struct Format(int BlockLength, int BlockBytes) {
        public static Format Of(GgufTensor tensor) => tensor.Type switch {
            "Q4_0" => new Format(32, 18),
            "Q4_1" => new Format(32, 20),
            "Q5_0" => new Format(32, 22),
            "Q5_1" => new Format(32, 24),
            "Q8_0" => new Format(32, 34),
            "Q4_K" => new Format(256, 144),
            "Q5_K" => new Format(256, 176),
            "Q6_K" => new Format(256, 210),
            "F32" or "F16" or "BF16" or "F64" or "I8" or "I16" or "I32" or "I64" => new Format(1, NumberFormat.SizeOf(tensor.Type)),
            _ => throw new NotSupportedException($"'{tensor.Name}' has the type {tensor.Type}, which is not supported. Use a file with numbers of 4 to 32 bits, such as one ending in Q4_K_M.")
        };
    }

    static string TypeName(uint type) => type switch {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 6 => "Q5_0", 7 => "Q5_1", 8 => "Q8_0", 10 => "Q2_K", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K",
        24 => "I8", 25 => "I16", 26 => "I32", 27 => "I64", 28 => "F64", 30 => "BF16", _ => $"number {type}"
    };

    private void ReadHeader(BinaryReader reader) {
        if (reader.ReadUInt32() is not Magic) {
            throw new FormatException("It does not start with GGUF.");
        }
        uint version = reader.ReadUInt32();
        if (version is not (2 or 3)) {
            throw new FormatException($"Version {version} is not supported.");
        }
        ulong tensorCount = reader.ReadUInt64(), entryCount = reader.ReadUInt64();
        for (ulong i = 0; i < entryCount; i++) {
            string key = ReadText(reader);
            metadata[key] = ReadValue(reader, reader.ReadUInt32());
        }
        List<(string Name, int[] Shape, string Type, long Offset)> found = [];
        for (ulong i = 0; i < tensorCount; i++) {
            string name = ReadText(reader);
            uint rank = reader.ReadUInt32();
            if (rank > 8) {
                throw new FormatException($"'{name}' has {rank} dimensions.");
            }
            int[] shape = new int[rank];
            for (int dimension = shape.Length - 1; dimension >= 0; dimension--) {
                shape[dimension] = checked((int) reader.ReadUInt64());                 // the file lists columns before rows
            }
            found.Add((name, shape, TypeName(reader.ReadUInt32()), checked((long) reader.ReadUInt64())));
        }
        long alignment = metadata.TryGetValue("general.alignment", out object? own) ? Convert.ToInt64(own) : 32;
        if (alignment < 1) {
            throw new FormatException("The alignment is wrong.");
        }
        long start = (file.Position + alignment - 1) / alignment * alignment;
        foreach ((string name, int[] shape, string type, long offset) in found) {
            GgufTensor tensor = new(name, shape, type) { Start = checked(start + offset) };
            // Types that cannot be read stay in the list. Only loading them fails.
            if (type is "F32" or "F16" or "BF16" or "F64" or "I8" or "I16" or "I32" or "I64" or "Q4_0" or "Q4_1" or "Q5_0" or "Q5_1" or "Q8_0" or "Q4_K" or "Q5_K" or "Q6_K") {
                Format format = Format.Of(tensor);
                long count = shape.Aggregate(1L, (product, length) => checked(product * length));
                if (shape.Length > 0 && shape[^1] % format.BlockLength is not 0) {
                    throw new FormatException($"The size of '{name}' does not fit its type {type}.");
                }
                tensor = tensor with { Size = count / format.BlockLength * format.BlockBytes };
                if (tensor.Start < 0 || tensor.Start + tensor.Size > file.Length) {
                    throw new FormatException($"'{name}' is cut off.");
                }
            }
            tensors[name] = tensor;
        }
    }

    private string ReadText(BinaryReader reader) {
        ulong length = reader.ReadUInt64();
        if (length > LongestText || (long) length > file.Length - file.Position) {
            throw new FormatException("A text is too long.");
        }
        return Encoding.UTF8.GetString(reader.ReadBytes((int) length));
    }

    private object ReadValue(BinaryReader reader, uint type) {
        switch (type) {
            case 0: return reader.ReadByte();
            case 1: return reader.ReadSByte();
            case 2: return reader.ReadUInt16();
            case 3: return reader.ReadInt16();
            case 4: return reader.ReadUInt32();
            case 5: return reader.ReadInt32();
            case 6: return reader.ReadSingle();
            case 7: return reader.ReadByte() is not 0;
            case 8: return ReadText(reader);
            case 10: return reader.ReadUInt64();
            case 11: return reader.ReadInt64();
            case 12: return reader.ReadDouble();
            case 9:
                uint inner = reader.ReadUInt32();
                ulong count = reader.ReadUInt64();
                if (count > (ulong) (file.Length - file.Position)) {
                    throw new FormatException("A list is too long.");
                }
                object[] values = new object[count];
                for (int i = 0; i < values.Length; i++) {
                    values[i] = ReadValue(reader, inner);
                }
                return values;
            default: throw new FormatException($"Unknown kind of setting: {type}.");
        }
    }

    static float Half(ReadOnlySpan<byte> bytes) => (float) BinaryPrimitives.ReadHalfLittleEndian(bytes);

    /// <summary>A scale and 32 signed bytes.</summary>
    static void ReadQ8(ReadOnlySpan<byte> source, Span<float> target) {
        float scale = Half(source);
        for (int i = 0; i < 32; i++) {
            target[i] = scale * (sbyte) source[2 + i];
        }
    }

    /// <summary>A scale and 32 numbers of 4 or 5 bits. The lower halves of the bytes hold the first 16. The numbers count from a lowest value, or from the middle if there is none. The fifth bits come first.</summary>
    static void ReadSmall(ReadOnlySpan<byte> source, Span<float> target, bool hasFifthBit, bool hasLowest) {
        float scale = Half(source), lowest = hasLowest ? Half(source[2..]) : 0;
        ReadOnlySpan<byte> rest = source[(hasLowest ? 4 : 2)..], codes = rest[(hasFifthBit ? 4 : 0)..];
        int middle = hasLowest ? 0 : hasFifthBit ? 16 : 8;
        for (int i = 0; i < 32; i++) {
            int code = codes[i % 16] >> 4 * (i / 16) & 15 | (hasFifthBit ? (rest[i / 8] >> i % 8 & 1) << 4 : 0);
            target[i] = scale * (code - middle) + lowest;
        }
    }

    /// <summary>Eight groups of 32 numbers of 4 or 5 bits. Each group has a scale and a lowest value of 6 bits, and these share two larger scales. The fifth bits of all groups come before the other four.</summary>
    static void ReadGroups(ReadOnlySpan<byte> source, Span<float> target, bool hasFifthBit) {
        float scale = Half(source), lowestScale = Half(source[2..]);
        ReadOnlySpan<byte> small = source.Slice(4, 12), codes = source[(hasFifthBit ? 48 : 16)..];
        for (int group = 0; group < 8; group++) {
            int own = group < 4 ? small[group] & 63 : small[group + 4] & 15 | small[group - 4] >> 6 << 4;
            int lowest = group < 4 ? small[group + 4] & 63 : small[group + 4] >> 4 | small[group] >> 6 << 4;
            for (int i = 0; i < 32; i++) {
                int code = codes[group / 2 * 32 + i] >> 4 * (group % 2) & 15 | (hasFifthBit ? (source[16 + i] >> group & 1) << 4 : 0);
                target[group * 32 + i] = scale * own * code - lowestScale * lowest;
            }
        }
    }

    /// <summary>Two halves of 128 numbers of 6 bits: first the lower four bits of all, then the upper two. Every 16 numbers have a scale of 8 bits, and one larger scale comes last.</summary>
    static void ReadQ6K(ReadOnlySpan<byte> source, Span<float> target) {
        float scale = Half(source[208..]);
        for (int i = 0; i < 256; i++) {
            int half = i / 128, quarter = i % 128 / 32, place = i % 32;
            int low = source[half * 64 + quarter % 2 * 32 + place] >> 4 * (quarter / 2) & 15, high = source[128 + half * 32 + place] >> 2 * quarter & 3;
            target[i] = scale * (sbyte) source[192 + i / 16] * ((low | high << 4) - 32);
        }
    }
}
