using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Grove.Core;
using Microsoft.Win32.SafeHandles;

namespace Grove.Data;

/// <summary>A dataset that can tell when its files have changed.</summary>
public interface IVersioned {
    /// <summary>Text that changes when the data changes.</summary>
    string Version { get; }
}

/// <summary>Samples that were prepared once and written into one large file. Reading them is much faster than decoding images again in every epoch, and the file may be larger than the memory.</summary>
/// <remarks>Pack the whole dataset first and split it afterwards. Augmentation belongs into the loader, so that it stays different in every epoch.</remarks>
public sealed class PackedDataset : IDataset<Sample>, IDisposable {
    static ReadOnlySpan<byte> Signature => "GROVEPK1"u8;

    private readonly SafeFileHandle file;
    private readonly (long Start, int[] InputShape, int[] TargetShape)[] entries;
    private readonly bool compact;

    private PackedDataset(string path) {
        file = File.OpenHandle(path);
        try {
            long length = RandomAccess.GetLength(file);
            byte[] head = Read(0, Signature.Length), tail = length < 16 ? [] : Read(length - 8, 8);
            long indexStart = tail.Length is 0 ? -1 : BinaryPrimitives.ReadInt64LittleEndian(tail);
            if (!head.AsSpan().SequenceEqual(Signature) || indexStart < Signature.Length || indexStart > length - 8 || length - indexStart > int.MaxValue) {
                throw new InvalidDataException($"{path} is not a packed dataset.");
            }
            using BinaryReader index = new(new MemoryStream(Read(indexStart, (int) (length - 8 - indexStart))));
            SourceVersion = index.ReadString();
            compact = index.ReadBoolean();
            entries = new (long, int[], int[])[index.ReadInt32()];
            for (int i = 0; i < entries.Length; i++) {
                entries[i] = (index.ReadInt64(), ReadShape(index), ReadShape(index));
            }
        } catch {
            file.Dispose();
            throw;
        }
    }

    private string SourceVersion { get; }

    /// <summary>True if the file was written now, and false if an earlier one still fits.</summary>
    public bool WasWritten { get; private init; }

    /// <inheritdoc/>
    public int Count => entries.Length;

    /// <inheritdoc/>
    public Sample this[int index] {
        get {
            (long start, int[] inputShape, int[] targetShape) = entries[index];
            int inputLength = Length(inputShape), targetLength = Length(targetShape);
            byte[] bytes = Read(start, inputLength * (compact ? 1 : 4) + targetLength * 4);
            float[] input = new float[inputLength];
            if (compact) {
                for (int i = 0; i < input.Length; i++) {
                    input[i] = bytes[i] / 255f;
                }
            } else {
                MemoryMarshal.Cast<byte, float>(bytes)[..inputLength].CopyTo(input);
            }
            float[] target = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(^(targetLength * 4)..)).ToArray();
            return new Sample(Tensor.FromArray(input, inputShape), Tensor.FromArray(target, targetShape));
        }
    }

    /// <summary>Opens a packed file. If there is none, or if the source or the preparation has changed, it is written first.</summary>
    /// <param name="path">The packed file.</param>
    /// <param name="source">Dataset to pack.</param>
    /// <param name="prepare">Work that is the same in every epoch, such as new ResizeShortSide(180).OnInput(), or null.</param>
    /// <param name="compact">Store inputs in 8 bits, like image files do. That takes a quarter of the space, but works only for values from 0 to 1.</param>
    /// <param name="progress">Gets the number of finished samples now and then, or null.</param>
    /// <returns>The packed dataset. Dispose it to close the file.</returns>
    public static PackedDataset Create(string path, IDataset<Sample> source, Func<Sample, Random, Sample>? prepare = null, bool compact = false, Action<int>? progress = null) {
        string version = VersionOf(source, prepare);
        if (File.Exists(path)) {
            PackedDataset? existing = null;
            try {
                existing = new PackedDataset(path);
            } catch (Exception error) when (error is InvalidDataException or EndOfStreamException) {
                // A damaged file is simply written again.
            }
            if (existing is not null && existing.SourceVersion == version && existing.compact == compact) {
                return existing;
            }
            existing?.Dispose();
        }
        string partial = path + ".partial";                      // a stopped run must not look complete
        using (FileStream target = File.Create(partial)) {
            Write(target, source, prepare, compact, version, progress);
        }
        File.Move(partial, path, overwrite: true);
        return new PackedDataset(path) { WasWritten = true };
    }

    /// <inheritdoc/>
    public void Dispose() => file.Dispose();

    static void Write(FileStream target, IDataset<Sample> source, Func<Sample, Random, Sample>? prepare, bool compact, string version, Action<int>? progress) {
        target.Write(Signature);
        using MemoryStream indexBytes = new();
        using BinaryWriter index = new(indexBytes);
        index.Write(version);
        index.Write(compact);
        index.Write(source.Count);
        int groupSize = 4 * Environment.ProcessorCount;
        for (int start = 0; start < source.Count; start += groupSize) {
            Sample[] group = new Sample[Math.Min(groupSize, source.Count - start)];
            Parallel.For(0, group.Length, i => group[i] = Prepare(source, prepare, start + i));
            foreach (Sample sample in group) {
                index.Write(target.Position);
                WriteShape(index, sample.Input.Shape);
                WriteShape(index, sample.Target.Shape);
                float[] input = sample.Input.ToArray();
                target.Write(compact ? Array.ConvertAll(input, ToByte) : MemoryMarshal.AsBytes<float>(input));
                target.Write(MemoryMarshal.AsBytes<float>(sample.Target.ToArray()));
            }
            progress?.Invoke(start + group.Length);
        }
        long indexStart = target.Position;
        target.Write(indexBytes.ToArray());
        byte[] tail = new byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(tail, indexStart);
        target.Write(tail);
    }

    /// <summary>Resizing can miss 0 and 1 by a rounding error, so very small overshoots are fine.</summary>
    static byte ToByte(float value) => value is >= -0.001f and <= 1.001f ? (byte) MathF.Round(Math.Clamp(value, 0, 1) * 255)
        : throw new ArgumentException($"The value {value} is not between 0 and 1. Use compact: false for such data.");

    static Sample Prepare(IDataset<Sample> source, Func<Sample, Random, Sample>? prepare, int index)
        => prepare is null ? source[index] : prepare(source[index], new Random(index));

    /// <summary>Describes the source. A few prepared samples are part of it, so a changed preparation is noticed too.</summary>
    static string VersionOf(IDataset<Sample> source, Func<Sample, Random, Sample>? prepare) {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(Encoding.UTF8.GetBytes($"{source.Count}|{(source as IVersioned)?.Version}"));
        foreach (int index in new[] { 0, source.Count / 2, source.Count - 1 }.Where(index => index >= 0 && index < source.Count).Distinct()) {
            Sample sample = Prepare(source, prepare, index);
            hash.AppendData(Encoding.UTF8.GetBytes(string.Join(",", sample.Input.Shape)));
            hash.AppendData(MemoryMarshal.AsBytes<float>(sample.Input.ToArray()));
            hash.AppendData(MemoryMarshal.AsBytes<float>(sample.Target.ToArray()));
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    static int Length(int[] shape) => shape.Aggregate(1, (product, size) => product * size);

    static void WriteShape(BinaryWriter writer, int[] shape) {
        writer.Write((byte) shape.Length);
        Array.ForEach(shape, writer.Write);
    }

    static int[] ReadShape(BinaryReader reader) {
        int[] shape = new int[reader.ReadByte()];
        for (int dim = 0; dim < shape.Length; dim++) {
            shape[dim] = reader.ReadInt32();
        }
        return shape;
    }

    private byte[] Read(long start, int count) {
        byte[] bytes = new byte[count];
        for (int done = 0; done < count;) {
            int read = RandomAccess.Read(file, bytes.AsSpan(done), start + done);
            if (read is 0) {
                throw new InvalidDataException("The packed file is cut off.");
            }
            done += read;
        }
        return bytes;
    }
}
