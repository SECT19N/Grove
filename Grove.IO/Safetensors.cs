using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Grove.Core;

namespace Grove.IO;

/// <summary>Numbers as they lie in a file.</summary>
/// <param name="Type">Name of the number type, such as "F32", "F16" or "I8".</param>
/// <param name="Shape">Size of each dimension.</param>
/// <param name="Bytes">The numbers, lowest byte first.</param>
public sealed record StoredArray(string Type, int[] Shape, byte[] Bytes) {
    /// <summary>Stores a tensor as 32-bit floats.</summary>
    /// <param name="tensor">The tensor.</param>
    /// <returns>The stored numbers.</returns>
    public static StoredArray Of(Tensor tensor) => new("F32", tensor.Shape, MemoryMarshal.AsBytes(tensor.ToArray().AsSpan()).ToArray());

    /// <summary>Converts the numbers to 32-bit floats.</summary>
    /// <returns>The tensor.</returns>
    public Tensor ToTensor() {
        float[] numbers = NumberFormat.ToFloats(Bytes, Type);
        return Kernels.Count(Shape) == numbers.Length ? new Tensor(numbers, [.. Shape]) : throw new ArgumentException($"{numbers.Length} values do not fill shape [{string.Join(", ", Shape)}].");
    }
}

/// <summary>Reads and writes safetensors files, the format most Python tools use for weights.</summary>
/// <remarks>Use it to exchange several named tensors with other programs. For models, use <see cref="ModelFile"/> or <see cref="Checkpoint"/>. More in the <see href="https://sect19n.github.io/Grove/guides/other-programs.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="Safetensors" /></example>
public static class Safetensors {
    const string MetadataKey = "__metadata__";
    const int LargestHeader = 100_000_000;

    /// <summary>Writes tensors as 32-bit floats. An existing file is replaced only once the new one is complete.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="tensors">Tensors by name.</param>
    /// <param name="metadata">Extra text to store, or null.</param>
    public static void Save(string path, IReadOnlyDictionary<string, Tensor> tensors, IReadOnlyDictionary<string, string>? metadata = null)
        => SaveStored(path, tensors.ToDictionary(entry => entry.Key, entry => StoredArray.Of(entry.Value)), metadata);

    /// <summary>Writes numbers of any type as they are. An existing file is replaced only once the new one is complete.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="tensors">Numbers by name.</param>
    /// <param name="metadata">Extra text to store, or null.</param>
    public static void SaveStored(string path, IReadOnlyDictionary<string, StoredArray> tensors, IReadOnlyDictionary<string, string>? metadata = null) {
        using MemoryStream json = new();
        long offset = 0;
        using (Utf8JsonWriter writer = new(json)) {
            writer.WriteStartObject();
            if (metadata is not null) {
                writer.WriteStartObject(MetadataKey);
                foreach ((string key, string value) in metadata) {
                    writer.WriteString(key, value);
                }
                writer.WriteEndObject();
            }
            foreach ((string name, StoredArray tensor) in tensors) {
                if (name is MetadataKey) {
                    throw new ArgumentException($"A tensor cannot be called {MetadataKey}.", nameof(tensors));
                }
                long size = tensor.Bytes.Length;
                if (size != NumberFormat.SizeOf(tensor.Type) * tensor.Shape.Aggregate(1L, (product, length) => product * length)) {
                    throw new ArgumentException($"The bytes of '{name}' do not fit its shape.", nameof(tensors));
                }
                writer.WriteStartObject(name);
                writer.WriteString("dtype", tensor.Type);
                writer.WriteStartArray("shape");
                foreach (int length in tensor.Shape) {
                    writer.WriteNumberValue(length);
                }
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(offset);
                writer.WriteNumberValue(offset + size);
                writer.WriteEndArray();
                writer.WriteEndObject();
                offset += size;
            }
            writer.WriteEndObject();
        }
        while (json.Length % 8 is not 0) {
            json.WriteByte((byte) ' ');                          // readers expect the numbers to start at a multiple of 8
        }
        AtomicFile.Write(path, file => {
            Span<byte> length = stackalloc byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(length, json.Length);
            file.Write(length);
            json.Position = 0;
            json.CopyTo(file);
            foreach (StoredArray tensor in tensors.Values) {
                file.Write(tensor.Bytes);
            }
        });
    }

    /// <summary>Reads all tensors. Other number types are converted to 32-bit floats.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>Tensors by name, and the extra text.</returns>
    public static (Dictionary<string, Tensor> Tensors, Dictionary<string, string> Metadata) Load(string path) {
        return Open(path, stored => stored.ToTensor());           // one at a time, so a large file is never in memory twice
    }

    /// <summary>Reads only the extra text, which is fast even for large files.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>Texts by name.</returns>
    public static Dictionary<string, string> LoadMetadata(string path) => Open(path, stored => stored, onlyMetadata: true).Item2;

    /// <summary>Reads all numbers in the types of the file.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>Numbers by name, and the extra text.</returns>
    public static (Dictionary<string, StoredArray> Tensors, Dictionary<string, string> Metadata) LoadStored(string path) => Open(path, stored => stored);

    /// <summary>Lists the tensors of a file. The numbers of each one are only read when they are needed, so a large file is never in memory as a whole.</summary>
    /// <remarks>Use it with <see cref="WeightMap"/> for files that are large compared with the memory. The file must stay where it is until then.</remarks>
    /// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="SafetensorsSources" /></example>
    /// <param name="path">File to read.</param>
    /// <returns>Tensors by name.</returns>
    public static Dictionary<string, WeightSource> Sources(string path) {
        return With(path, file => ReadHeader(file, false).Places.ToDictionary(entry => entry.Name, entry => new WeightSource(entry.Shape, () => With(path, own => ReadNumbers(own, entry).ToTensor()))));
    }

    static (Dictionary<string, T>, Dictionary<string, string>) Open<T>(string path, Func<StoredArray, T> convert, bool onlyMetadata = false) => With(path, file => {
        (List<Place> places, Dictionary<string, string> metadata) = ReadHeader(file, onlyMetadata);
        Dictionary<string, T> tensors = [];
        foreach (Place place in places) {
            tensors[place.Name] = convert(ReadNumbers(file, place));
        }
        return (tensors, metadata);
    });

    static T With<T>(string path, Func<FileStream, T> read) {
        using FileStream file = File.OpenRead(path);
        try {
            return read(file);
        } catch (Exception error) when (error is JsonException or InvalidOperationException or KeyNotFoundException or FormatException or EndOfStreamException or OverflowException) {
            throw new InvalidDataException($"{path} is not a valid safetensors file: {error.Message}", error);
        }
    }

    /// <summary>Where the numbers of a tensor lie.</summary>
    readonly record struct Place(string Name, string Type, int[] Shape, long Start, long Length);

    static StoredArray ReadNumbers(FileStream file, Place place) {
        byte[] bytes = new byte[place.Length];
        file.Position = place.Start;
        file.ReadExactly(bytes);
        return new StoredArray(place.Type, place.Shape, bytes);
    }

    static (List<Place> Places, Dictionary<string, string> Metadata) ReadHeader(FileStream file, bool onlyMetadata) {
        byte[] lengthBytes = new byte[8];
        file.ReadExactly(lengthBytes);
        long headerLength = BinaryPrimitives.ReadInt64LittleEndian(lengthBytes), dataStart = 8 + headerLength;
        if (headerLength is < 2 or > LargestHeader || dataStart > file.Length) {
            throw new FormatException("The header length is wrong.");
        }
        byte[] header = new byte[headerLength];
        file.ReadExactly(header);
        using JsonDocument json = JsonDocument.Parse(Encoding.UTF8.GetString(header));
        List<Place> places = [];
        Dictionary<string, string> metadata = [];
        foreach (JsonProperty entry in json.RootElement.EnumerateObject()) {
            if (entry.Name is MetadataKey) {
                foreach (JsonProperty text in entry.Value.EnumerateObject()) {
                    metadata[text.Name] = text.Value.GetString() ?? "";
                }
                continue;
            }
            if (onlyMetadata) {
                continue;
            }
            int[] shape = [.. entry.Value.GetProperty("shape").EnumerateArray().Select(length => length.GetInt32())];
            string type = entry.Value.GetProperty("dtype").GetString() ?? "";
            JsonElement offsets = entry.Value.GetProperty("data_offsets");
            long start = offsets[0].GetInt64(), end = offsets[1].GetInt64();
            int count = shape.Aggregate(1, (product, length) => length < 0 ? throw new FormatException("A size is negative.") : checked(product * length));
            if (start < 0 || end > file.Length - dataStart || end - start != (long) count * NumberFormat.SizeOf(type)) {
                throw new FormatException($"The position of '{entry.Name}' is wrong.");
            }
            places.Add(new Place(entry.Name, type, shape, dataStart + start, end - start));
        }
        return (places, metadata);
    }
}

/// <summary>Reads and writes single arrays in the format of numpy.save.</summary>
/// <remarks>Use it to exchange single arrays with Python. More in the <see href="https://sect19n.github.io/Grove/guides/other-programs.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/FileExamples.cs" region="Npy" /></example>
public static class Npy {
    /// <summary>Writes a tensor as 32-bit floats.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="tensor">Tensor to write.</param>
    public static void Save(string path, Tensor tensor) {
        string shape = string.Concat(tensor.Shape.Select(length => $"{length}, "));
        string header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape}), }}";
        header = header.PadRight((10 + header.Length + 1 + 63) / 64 * 64 - 11) + "\n";
        AtomicFile.Write(path, file => {
            file.Write([0x93, (byte) 'N', (byte) 'U', (byte) 'M', (byte) 'P', (byte) 'Y', 1, 0, (byte) header.Length, (byte) (header.Length >> 8)]);
            file.Write(Encoding.ASCII.GetBytes(header));
            file.Write(MemoryMarshal.AsBytes(tensor.ToArray().AsSpan()));
        });
    }

    /// <summary>Reads an array. Other number types are converted to 32-bit floats.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>The tensor.</returns>
    public static Tensor Load(string path) {
        byte[] file = File.ReadAllBytes(path);
        if (file.Length < 12 || !file.AsSpan(1, 5).SequenceEqual("NUMPY"u8)) {
            throw new InvalidDataException($"{path} is not a numpy file.");
        }
        int start = file[6] is 1 ? 10 : 12;
        long headerLength = file[6] is 1 ? BinaryPrimitives.ReadUInt16LittleEndian(file.AsSpan(8)) : BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(8));
        if (start + headerLength > file.Length) {
            throw new InvalidDataException($"{path} is cut off.");
        }
        string header = Encoding.UTF8.GetString(file, start, (int) headerLength);
        string type = Between(header, "'descr': '", "'");
        if (!Between(header, "'fortran_order': ", ",").Contains("False")) {
            throw new NotSupportedException("Arrays stored column by column are not supported. Use numpy.ascontiguousarray before saving.");
        }
        int[] shape = [.. Between(header, "'shape': (", ")").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)];
        string name = type switch {
            "<f4" => "F32", "<f8" => "F64", "<f2" => "F16", "<i8" => "I64", "<i4" => "I32", "<i2" => "I16", "|i1" => "I8", "|u1" => "U8", "|b1" => "BOOL",
            _ => throw new NotSupportedException($"Numbers of type '{type}' are not supported.")
        };
        float[] values = NumberFormat.ToFloats(file.AsSpan(start + (int) headerLength), name);
        if (shape.Aggregate(1L, (product, length) => product * length) != values.Length) {
            throw new InvalidDataException($"{path} is cut off.");
        }
        return Tensor.FromArray(values, shape);
    }

    static string Between(string text, string before, string after) {
        int start = text.IndexOf(before, StringComparison.Ordinal);
        int end = start < 0 ? -1 : text.IndexOf(after, start + before.Length, StringComparison.Ordinal);
        return end < 0 ? throw new InvalidDataException("The numpy header is damaged.") : text[(start + before.Length)..end];
    }
}

/// <summary>Converts stored numbers of other types.</summary>
static class NumberFormat {
    /// <summary>Bytes per number.</summary>
    public static int SizeOf(string type) => type switch {
        "F64" or "I64" => 8,
        "F32" or "I32" => 4,
        "F16" or "BF16" or "I16" => 2,
        "I8" or "U8" or "BOOL" => 1,
        _ => throw new NotSupportedException($"Numbers of type '{type}' are not supported.")
    };

    /// <summary>Reads little-endian numbers.</summary>
    public static float[] ToFloats(ReadOnlySpan<byte> bytes, string type) {
        int size = SizeOf(type);
        float[] values = new float[bytes.Length / size];
        for (int i = 0; i < values.Length; i++) {
            ReadOnlySpan<byte> number = bytes.Slice(i * size, size);
            values[i] = type switch {
                "F64" => (float) BinaryPrimitives.ReadDoubleLittleEndian(number),
                "F32" => BinaryPrimitives.ReadSingleLittleEndian(number),
                "F16" => (float) BinaryPrimitives.ReadHalfLittleEndian(number),
                "BF16" => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(number) << 16),     // the upper half of a float
                "I64" => BinaryPrimitives.ReadInt64LittleEndian(number),
                "I32" => BinaryPrimitives.ReadInt32LittleEndian(number),
                "I16" => BinaryPrimitives.ReadInt16LittleEndian(number),
                "I8" => (sbyte) number[0],
                _ => number[0]
            };
        }
        return values;
    }
}

/// <summary>Writes files so that a crash never leaves half a file under the final name.</summary>
static class AtomicFile {
    /// <summary>Writes to a temporary file and renames it at the end.</summary>
    /// <param name="path">Final name.</param>
    /// <param name="write">Writes the contents.</param>
    public static void Write(string path, Action<FileStream> write) {
        string? folder = Path.GetDirectoryName(Path.GetFullPath(path));
        if (folder is not null) {
            Directory.CreateDirectory(folder);
        }
        string temporary = $"{path}.{Guid.NewGuid():N}.tmp";
        try {
            using (FileStream file = File.Create(temporary)) {
                write(file);
                file.Flush(flushToDisk: true);
            }
            File.Move(temporary, path, overwrite: true);
        } finally {
            File.Delete(temporary);
        }
    }
}
