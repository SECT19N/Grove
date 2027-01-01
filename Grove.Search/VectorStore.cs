using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Grove.Core;
using Grove.IO;

namespace Grove.Search;

/// <summary>Keeps vectors in blocks, so that growing copies nothing and saving needs no second copy of everything.</summary>
abstract class VectorStore(int size) {
    /// <summary>Rows per block.</summary>
    protected const int BlockRows = 4096;

    public int Size => size;

    public int Rows { get; protected set; }

    /// <summary>Creates an empty store for a number type.</summary>
    public static VectorStore Create(NumberType type, int size) => type switch {
        NumberType.Float32 => new FloatStore(size), NumberType.Int8 => new ByteStore(size),
        _ => throw new NotSupportedException($"An index keeps its vectors as {NumberType.Float32} or {NumberType.Int8}, not as {type}.")
    };

    public abstract void Add(ReadOnlySpan<float> vector);

    /// <summary>Brings a vector into the form that is compared with the stored ones.</summary>
    public abstract Probe Prepare(ReadOnlySpan<float> vector);

    /// <summary>Sum of the products of a prepared vector and a stored one.</summary>
    public abstract float Score(Probe probe, int row);

    /// <summary>The same for two stored ones.</summary>
    public abstract float Score(int first, int second);

    public abstract void Read(int row, Span<float> target);

    public abstract void Write(Dictionary<string, StoredArray> arrays);

    public abstract void Load(StoredFile file, int rows);

    /// <summary>A store with only some of the rows.</summary>
    public VectorStore Keep(int[] kept, NumberType type) {
        VectorStore result = Create(type, size);
        float[] vector = new float[size];
        foreach (int row in kept) {
            Read(row, vector);
            result.Add(vector);
        }
        return result;
    }

    /// <summary>A vector that is compared with the stored ones. Only one of the two forms is used.</summary>
    public readonly record struct Probe(float[] Numbers, short[] Codes, float Scale);

    /// <summary>Rows of numbers in blocks of bytes, which is also their form in the file.</summary>
    protected sealed class Blocks<T>(int width, string name, string type) where T : unmanaged {
        private readonly List<byte[]> blocks = [];
        private readonly int rowBytes = width * Marshal.SizeOf<T>();

        public Span<T> Row(int row) => MemoryMarshal.Cast<byte, T>(blocks[row / BlockRows].AsSpan(row % BlockRows * rowBytes, rowBytes));

        public Span<T> New(int row) {
            const int FirstRows = 16;
            if (row == blocks.Count * BlockRows) {
                blocks.Add(new byte[FirstRows * rowBytes]);
            } else if (row % BlockRows * rowBytes >= blocks[^1].Length) {
                byte[] larger = new byte[Math.Min(BlockRows * rowBytes, Math.Max(FirstRows * rowBytes, 2 * blocks[^1].Length))];
                blocks[^1].CopyTo(larger, 0);
                blocks[^1] = larger;
            }
            return Row(row);
        }

        public void Write(Dictionary<string, StoredArray> arrays, int rows) {
            for (int block = 0; block * BlockRows < rows; block++) {
                int count = Math.Min(BlockRows, rows - block * BlockRows);
                arrays[$"{name}.{block}"] = new StoredArray(type, [count, width], blocks[block].Length == count * rowBytes ? blocks[block] : blocks[block][..(count * rowBytes)]);
            }
        }

        public void Load(StoredFile file, int rows) {
            for (int block = 0; block * BlockRows < rows; block++) {
                blocks.Add(file.Bytes($"{name}.{block}", type, Math.Min(BlockRows, rows - block * BlockRows), width));
            }
        }
    }
}

/// <summary>Vectors as 32-bit floats.</summary>
sealed class FloatStore(int size) : VectorStore(size) {
    private readonly Blocks<float> vectors = new(size, "vectors", "F32");

    public override void Add(ReadOnlySpan<float> vector) => vector.CopyTo(vectors.New(Rows++));

    public override Probe Prepare(ReadOnlySpan<float> vector) => new(vector.ToArray(), [], 1);

    public override float Score(Probe probe, int row) => Kernels.Dot(probe.Numbers, vectors.Row(row));

    public override float Score(int first, int second) => Kernels.Dot(vectors.Row(first), vectors.Row(second));

    public override void Read(int row, Span<float> target) => vectors.Row(row).CopyTo(target);

    public override void Write(Dictionary<string, StoredArray> arrays) => vectors.Write(arrays, Rows);

    public override void Load(StoredFile file, int rows) {
        vectors.Load(file, rows);
        Rows = rows;
        for (int row = 0; row < rows; row++) {
            foreach (float number in vectors.Row(row)) {
                file.Check(float.IsFinite(number), $"vector {row} has a number that is not finite");
            }
        }
    }
}

/// <summary>Vectors with one byte per number and a scale for each vector. The question keeps more digits, so only the stored side loses some.</summary>
sealed class ByteStore(int size) : VectorStore(size) {
    private readonly Blocks<sbyte> codes = new(size, "vectors", "I8");
    private readonly Blocks<float> scales = new(1, "scales", "F32");

    /// <summary>Largest code of a question whose sum of products still fits into 32 bits.</summary>
    private readonly int largest = (int) Math.Min(short.MaxValue, int.MaxValue / (128L * size));

    public override void Add(ReadOnlySpan<float> vector) {
        float scale = Largest(vector) / sbyte.MaxValue;
        Span<sbyte> target = codes.New(Rows);
        for (int i = 0; i < vector.Length; i++) {
            target[i] = scale is 0 ? (sbyte) 0 : (sbyte) Math.Clamp(MathF.Round(vector[i] / scale), -sbyte.MaxValue, sbyte.MaxValue);
        }
        scales.New(Rows++)[0] = scale;
    }

    public override Probe Prepare(ReadOnlySpan<float> vector) {
        float scale = Largest(vector) / largest;
        short[] result = new short[vector.Length];
        for (int i = 0; i < result.Length && scale > 0; i++) {
            result[i] = (short) Math.Clamp(MathF.Round(vector[i] / scale), -largest, largest);
        }
        return new Probe([], result, scale);
    }

    public override float Score(Probe probe, int row) => Dot(probe.Codes, codes.Row(row)) * probe.Scale * scales.Row(row)[0];

    public override float Score(int first, int second) {
        Span<short> wide = stackalloc short[Size];
        ReadOnlySpan<sbyte> narrow = codes.Row(first);
        for (int i = 0; i < narrow.Length; i++) {
            wide[i] = narrow[i];
        }
        return Dot(wide, codes.Row(second)) * scales.Row(first)[0] * scales.Row(second)[0];
    }

    public override void Read(int row, Span<float> target) {
        ReadOnlySpan<sbyte> own = codes.Row(row);
        float scale = scales.Row(row)[0];
        for (int i = 0; i < own.Length; i++) {
            target[i] = own[i] * scale;
        }
    }

    public override void Write(Dictionary<string, StoredArray> arrays) {
        codes.Write(arrays, Rows);
        scales.Write(arrays, Rows);
    }

    public override void Load(StoredFile file, int rows) {
        codes.Load(file, rows);
        scales.Load(file, rows);
        Rows = rows;
        for (int row = 0; row < rows; row++) {
            file.Check(float.IsFinite(scales.Row(row)[0]), $"the scale of vector {row} is not finite");
        }
    }

    static float Largest(ReadOnlySpan<float> vector) {
        float largest = 0;
        foreach (float number in vector) {
            largest = MathF.Max(largest, MathF.Abs(number));
        }
        return largest;
    }

    static int Dot(ReadOnlySpan<short> left, ReadOnlySpan<sbyte> right) {
        int i = 0, total = 0;
        ref short first = ref MemoryMarshal.GetReference(left);
        ref sbyte second = ref MemoryMarshal.GetReference(right);
        if (Avx2.IsSupported) {
            Vector256<int> sum = Vector256<int>.Zero;
            for (; i <= left.Length - Vector256<short>.Count; i += Vector256<short>.Count) {
                sum += Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref first, (nuint) i), Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref second, (nuint) i)));
            }
            total = Vector256.Sum(sum);
        } else {
            Vector<int> sum = Vector<int>.Zero;
            for (; i <= left.Length - Vector<sbyte>.Count; i += Vector<sbyte>.Count) {
                Vector.Widen(Vector.LoadUnsafe(ref second, (nuint) i), out Vector<short> low, out Vector<short> high);
                sum += Products(Vector.LoadUnsafe(ref first, (nuint) i), low) + Products(Vector.LoadUnsafe(ref first, (nuint) (i + Vector<short>.Count)), high);
            }
            total = Vector.Sum(sum);
        }
        for (; i < left.Length; i++) {
            total += left[i] * right[i];
        }
        return total;
    }

    static Vector<int> Products(Vector<short> a, Vector<short> b) {
        Vector.Widen(a, out Vector<int> aLow, out Vector<int> aHigh);
        Vector.Widen(b, out Vector<int> bLow, out Vector<int> bHigh);
        return aLow * bLow + aHigh * bHigh;
    }
}
