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
/// <remarks>
/// <para>Use it if reading large photos takes longer than training on them.</para>
/// <para>Pack the whole dataset first and split it afterwards. Augmentation belongs into the loader, so that it stays different in every epoch. A <see cref="MultiSample"/> keeps its names. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="PackedDataset" /></example>
public sealed class PackedDataset : IDataset<Sample>, IDisposable {
    static ReadOnlySpan<byte> Signature => "GROVEPK2"u8;

    private readonly SafeFileHandle file;
    private readonly (long Start, int[][] InputShapes, int[][] TargetShapes)[] entries;
    private readonly string[] inputNames;
    private readonly string[] targetNames;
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
            inputNames = ReadNames(index);
            targetNames = ReadNames(index);
            entries = new (long, int[][], int[][])[index.ReadInt32()];
            for (int i = 0; i < entries.Length; i++) {
                entries[i] = (index.ReadInt64(), ReadShapes(index, inputNames.Length), ReadShapes(index, targetNames.Length));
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
            (long start, int[][] inputShapes, int[][] targetShapes) = entries[index];
            byte[] bytes = Read(start, inputShapes.Sum(shape => Length(shape) * (IsSmall(shape) ? 1 : 4)) + targetShapes.Sum(shape => Length(shape) * 4));
            int position = 0;
            Tensor[] inputs = Array.ConvertAll(inputShapes, shape => Next(shape, IsSmall(shape))), targets = Array.ConvertAll(targetShapes, shape => Next(shape, small: false));
            return inputNames.Length is 0 ? new Sample(inputs[0], targets[0]) : new MultiSample(Named(inputNames, inputs), Named(targetNames, targets));

            Tensor Next(int[] shape, bool small) {
                float[] values = new float[Length(shape)];
                ReadOnlySpan<byte> own = bytes.AsSpan(position, values.Length * (small ? 1 : 4));
                position += own.Length;
                if (small) {
                    for (int i = 0; i < values.Length; i++) {
                        values[i] = own[i] / 255f;
                    }
                } else {
                    MemoryMarshal.Cast<byte, float>(own).CopyTo(values);
                }
                return Tensor.FromArray(values, shape);
            }
        }
    }

    private bool IsSmall(int[] shape) => IsSmall(shape, compact, isNamed: inputNames.Length > 0);

    /// <summary>With names, only images are stored in 8 bits. A table row next to them keeps its exact numbers.</summary>
    static bool IsSmall(int[] shape, bool compact, bool isNamed) => compact && (!isNamed || shape.Length is 3);

    static Dictionary<string, Tensor> Named(string[] names, Tensor[] values) => names.Zip(values).ToDictionary(pair => pair.First, pair => pair.Second);

    /// <summary>Opens a packed file. If there is none, or if the source or the preparation has changed, it is written first.</summary>
    /// <param name="path">The packed file.</param>
    /// <param name="source">Dataset to pack.</param>
    /// <param name="prepare">Work that is the same in every epoch, such as new ResizeShortSide(180).OnInput(), or null.</param>
    /// <param name="compact">Store inputs in 8 bits, like image files do. That takes a quarter of the space, but works only for values from 0 to 1. Of named inputs, it affects only images, shaped [channels, height, width].</param>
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
        MultiSample? first = source.Count > 0 ? Prepare(source, prepare, 0) as MultiSample : null;
        string[] inputNames = first is null ? [] : [.. first.Inputs.Keys], targetNames = first is null ? [] : [.. first.Targets.Keys];
        WriteNames(index, inputNames);
        WriteNames(index, targetNames);
        index.Write(source.Count);
        int groupSize = 4 * Environment.ProcessorCount;
        for (int start = 0; start < source.Count; start += groupSize) {
            Sample[] group = new Sample[Math.Min(groupSize, source.Count - start)];
            Parallel.For(0, group.Length, i => group[i] = Prepare(source, prepare, start + i));
            foreach (Sample sample in group) {
                index.Write(target.Position);
                (Tensor[] inputs, Tensor[] targets) = PartsOf(sample, inputNames, targetNames);
                Array.ForEach(inputs, value => WriteShape(index, value.Shape));
                Array.ForEach(targets, value => WriteShape(index, value.Shape));
                foreach (Tensor input in inputs) {
                    float[] values = input.ToArray();
                    target.Write(IsSmall(input.Shape, compact, inputNames.Length > 0) ? Array.ConvertAll(values, ToByte) : MemoryMarshal.AsBytes<float>(values));
                }
                foreach (Tensor wanted in targets) {
                    target.Write(MemoryMarshal.AsBytes<float>(wanted.ToArray()));
                }
            }
            progress?.Invoke(start + group.Length);
        }
        long indexStart = target.Position;
        target.Write(indexBytes.ToArray());
        byte[] tail = new byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(tail, indexStart);
        target.Write(tail);
    }

    /// <summary>All tensors of a sample in the order of the names.</summary>
    static (Tensor[] Inputs, Tensor[] Targets) PartsOf(Sample sample, string[] inputNames, string[] targetNames) {
        MultiSample? named = sample as MultiSample;
        if (named is null != inputNames.Length is 0 || named is not null && !(named.Inputs.Keys.ToHashSet().SetEquals(inputNames) && named.Targets.Keys.ToHashSet().SetEquals(targetNames))) {
            throw new ArgumentException("All samples of a packed dataset need the same names.");
        }
        return named is null ? ([sample.Input], [sample.Target]) : (Array.ConvertAll(inputNames, name => named.Inputs[name]), Array.ConvertAll(targetNames, name => named.Targets[name]));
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
            IEnumerable<(string Name, Tensor Value)> parts = sample is MultiSample named ? named.Inputs.Concat(named.Targets).Select(entry => (entry.Key, entry.Value)) : [("", sample.Input), ("", sample.Target)];
            foreach ((string name, Tensor value) in parts) {
                hash.AppendData(Encoding.UTF8.GetBytes($"{name}|{string.Join(",", value.Shape)}|"));
                hash.AppendData(MemoryMarshal.AsBytes<float>(value.ToArray()));
            }
        }
        return Convert.ToHexString(hash.GetHashAndReset());
    }

    static int Length(int[] shape) => shape.Aggregate(1, (product, size) => product * size);

    static void WriteNames(BinaryWriter writer, string[] names) {
        writer.Write(names.Length);
        Array.ForEach(names, writer.Write);
    }

    static string[] ReadNames(BinaryReader reader) {
        string[] names = new string[reader.ReadInt32()];
        for (int i = 0; i < names.Length; i++) {
            names[i] = reader.ReadString();
        }
        return names;
    }

    /// <summary>One shape for each name, and one shape if there are no names.</summary>
    static int[][] ReadShapes(BinaryReader reader, int nameCount) {
        int[][] shapes = new int[Math.Max(1, nameCount)][];
        for (int i = 0; i < shapes.Length; i++) {
            shapes[i] = ReadShape(reader);
        }
        return shapes;
    }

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
