using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Grove.Core;

namespace Grove.IO;

/// <summary>Reads and writes safetensors files, the format most Python tools use for weights.</summary>
public static class Safetensors {
    const string MetadataKey = "__metadata__";
    const int LargestHeader = 100_000_000;

    /// <summary>Writes tensors as 32-bit floats. An existing file is replaced only once the new one is complete.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="tensors">Tensors by name.</param>
    /// <param name="metadata">Extra text to store, or null.</param>
    public static void Save(string path, IReadOnlyDictionary<string, Tensor> tensors, IReadOnlyDictionary<string, string>? metadata = null) {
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
            foreach ((string name, Tensor tensor) in tensors) {
                if (name is MetadataKey) {
                    throw new ArgumentException($"A tensor cannot be called {MetadataKey}.", nameof(tensors));
                }
                long size = 4 * tensor.Shape.Aggregate(1L, (product, length) => product * length);
                writer.WriteStartObject(name);
                writer.WriteString("dtype", "F32");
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
            foreach (Tensor tensor in tensors.Values) {
                file.Write(MemoryMarshal.AsBytes(tensor.ToArray().AsSpan()));
            }
        });
    }

    /// <summary>Reads all tensors. Other number types are converted to 32-bit floats.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>Tensors by name, and the extra text.</returns>
    public static (Dictionary<string, Tensor> Tensors, Dictionary<string, string> Metadata) Load(string path) {
        using FileStream file = File.OpenRead(path);
        try {
            return Read(file);
        } catch (Exception error) when (error is JsonException or InvalidOperationException or KeyNotFoundException or FormatException or EndOfStreamException or OverflowException) {
            throw new InvalidDataException($"{path} is not a valid safetensors file: {error.Message}", error);
        }
    }

    static (Dictionary<string, Tensor>, Dictionary<string, string>) Read(FileStream file) {
        byte[] lengthBytes = new byte[8];
        file.ReadExactly(lengthBytes);
        long headerLength = BinaryPrimitives.ReadInt64LittleEndian(lengthBytes), dataStart = 8 + headerLength;
        if (headerLength is < 2 or > LargestHeader || dataStart > file.Length) {
            throw new FormatException("The header length is wrong.");
        }
        byte[] header = new byte[headerLength];
        file.ReadExactly(header);
        using JsonDocument json = JsonDocument.Parse(Encoding.UTF8.GetString(header));
        Dictionary<string, Tensor> tensors = [];
        Dictionary<string, string> metadata = [];
        foreach (JsonProperty entry in json.RootElement.EnumerateObject()) {
            if (entry.Name is MetadataKey) {
                foreach (JsonProperty text in entry.Value.EnumerateObject()) {
                    metadata[text.Name] = text.Value.GetString() ?? "";
                }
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
            byte[] bytes = new byte[end - start];
            file.Position = dataStart + start;
            file.ReadExactly(bytes);
            tensors[entry.Name] = Tensor.FromArray(NumberFormat.ToFloats(bytes, type), shape);
        }
        return (tensors, metadata);
    }
}

/// <summary>Reads and writes single arrays in the format of numpy.save.</summary>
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
