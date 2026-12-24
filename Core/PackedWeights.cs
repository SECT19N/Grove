using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Grove.Core;

/// <summary>Ways to store the numbers of a weight. Fewer bits save memory and lose precision.</summary>
public enum NumberType {
    /// <summary>32-bit float: 4 bytes. The type used for training.</summary>
    Float32,

    /// <summary>16-bit float: 2 bytes, about 3 digits, up to 65504.</summary>
    Float16,

    /// <summary>16-bit float with the range of a 32-bit one: 2 bytes, about 2 digits.</summary>
    BFloat16,

    /// <summary>8-bit integer with one scale per output: 1 byte. Dense layers and convolutions calculate with it directly.</summary>
    Int8,

    /// <summary>4-bit integer with one scale per 32 values: about 0.6 bytes.</summary>
    Int4,

    /// <summary>4-bit code for values that lie like a bell curve, with one scale per 64 values: about 0.6 bytes. Often better than <see cref="Int4"/>.</summary>
    Nf4,

    /// <summary>Only -1, 0 and 1 with one scale per output: 2 bits. Only for models trained with it.</summary>
    Ternary
}

/// <summary>Weights stored in a small number type. They cannot be trained. Layers unpack them while they run, or calculate with them directly.</summary>
public sealed class PackedWeights {
    const int Int4Block = 32;
    const int Nf4Block = 64;

    /// <summary>The 16 values of the NF4 code: equally likely parts of a bell curve, from the QLoRA paper.</summary>
    static readonly float[] Nf4Codes = [-1f, -0.6961928f, -0.5250730f, -0.3949175f, -0.2844414f, -0.1847734f, -0.0911704f, 0f,
                                        0.0795803f, 0.1609302f, 0.2461123f, 0.3379152f, 0.4407098f, 0.5626170f, 0.7229568f, 1f];

    private readonly int[] shape;
    private readonly byte[]? data;
    private readonly float[] scales;

    private PackedWeights(NumberType type, int[] shape, bool outputsLast, byte[]? data, float[] scales, Int8Matrix? matrix = null) {
        Type = type;
        this.shape = shape;
        OutputsLast = outputsLast;
        this.data = data;
        this.scales = scales;
        Matrix = matrix;
    }

    /// <summary>How the numbers are stored.</summary>
    public NumberType Type { get; }

    /// <summary>Shape of the weight.</summary>
    public int[] Shape => shape;

    /// <summary>True if the last dimension stands for the outputs.</summary>
    public bool OutputsLast { get; }

    /// <summary>The scales. One per output or per block, and none for the float types.</summary>
    public float[] Scales => scales;

    /// <summary>Memory used, in bytes.</summary>
    public long ByteCount => (data?.Length ?? Matrix!.ByteCount) + 4L * scales.Length;

    /// <summary>The numbers ready for fast multiplication. Only for <see cref="NumberType.Int8"/>.</summary>
    internal Int8Matrix? Matrix { get; }

    private int Rows => shape[0];

    private int RowLength => Kernels.Count(shape) / Math.Max(1, shape[0]);

    /// <summary>Stores a tensor in another number type.</summary>
    /// <param name="values">Weights with at least two dimensions.</param>
    /// <param name="type">Any type except <see cref="NumberType.Float32"/>.</param>
    /// <param name="outputsLast">True if the last dimension stands for the outputs, false for the first.</param>
    /// <returns>The packed weights.</returns>
    public static PackedWeights Pack(Tensor values, NumberType type, bool outputsLast = false) {
        if (values.Rank < 2) {
            throw new ArgumentException("Only weights with at least two dimensions can be packed.", nameof(values));
        }
        if (type is not (NumberType.Float16 or NumberType.BFloat16) && Array.Exists(values.Data, value => !float.IsFinite(value))) {
            throw new ArgumentException("The weights contain infinite or undefined numbers.", nameof(values));
        }
        float[] numbers = values.Data;
        int[] shape = values.Shape;
        int rows = shape[0], length = numbers.Length / Math.Max(1, rows);
        switch (type) {
            case NumberType.Float16:
            case NumberType.BFloat16: {
                byte[] bytes = new byte[2 * numbers.Length];
                for (int i = 0; i < numbers.Length; i++) {
                    BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2 * i), type is NumberType.Float16 ? BitConverter.HalfToUInt16Bits((Half) numbers[i]) : ToBFloat(numbers[i]));
                }
                return new PackedWeights(type, shape, outputsLast, bytes, []);
            }
            case NumberType.Int8: {
                float[] scales = OutputScales(numbers, shape, outputsLast, static own => own.Largest / 127);
                sbyte[] codes = new sbyte[numbers.Length];
                for (int i = 0; i < numbers.Length; i++) {
                    codes[i] = (sbyte) Math.Clamp((int) MathF.Round(numbers[i] / scales[OutputOf(i, shape, outputsLast)]), -127, 127);
                }
                return new PackedWeights(type, shape, outputsLast, null, scales, new Int8Matrix(codes, shape, outputsLast));
            }
            case NumberType.Ternary: {
                // The mean size, or the common size if the numbers are ternary already.
                float[] scales = OutputScales(numbers, shape, outputsLast, static own => own.Largest <= 1.0001f * own.SmallestAboveZero ? own.Largest : own.Mean);
                byte[] bytes = new byte[rows * ((length + 3) / 4)];
                for (int i = 0; i < numbers.Length; i++) {
                    int code = Math.Clamp((int) MathF.Round(numbers[i] / scales[OutputOf(i, shape, outputsLast)]), -1, 1) + 1, place = i % length;
                    bytes[i / length * ((length + 3) / 4) + place / 4] |= (byte) (code << 2 * (place % 4));
                }
                return new PackedWeights(type, shape, outputsLast, bytes, scales);
            }
            case NumberType.Int4:
            case NumberType.Nf4: {
                int block = BlockOf(type), blocks = (length + block - 1) / block, rowBytes = (length + 1) / 2;
                float[] scales = new float[rows * blocks];
                byte[] bytes = new byte[rows * rowBytes];
                for (int i = 0; i < scales.Length; i++) {
                    int row = i / blocks, first = i % blocks * block;
                    ReadOnlySpan<float> own = numbers.AsSpan(row * length + first, Math.Min(block, length - first));
                    float extreme = 0;
                    foreach (float value in own) {
                        extreme = MathF.Abs(value) > MathF.Abs(extreme) ? value : extreme;
                    }
                    // The largest number gets the code -8, which has no counterpart +8.
                    float scale = extreme is 0 ? 1 : type is NumberType.Int4 ? extreme / -8 : MathF.Abs(extreme);
                    scales[i] = scale;
                    for (int j = 0; j < own.Length; j++) {
                        int code = type is NumberType.Int4 ? Math.Clamp((int) MathF.Round(own[j] / scale) + 8, 0, 15) : NearestNf4(own[j] / scale);
                        bytes[row * rowBytes + (first + j) / 2] |= (byte) (code << 4 * (j % 2));
                    }
                }
                return new PackedWeights(type, shape, outputsLast, bytes, scales);
            }
            default:
                throw new ArgumentException($"{type} is not a packed type.", nameof(type));
        }
    }

    /// <summary>Builds packed weights from saved bytes.</summary>
    /// <param name="type">How the numbers are stored.</param>
    /// <param name="shape">Shape of the weight.</param>
    /// <param name="outputsLast">True if the last dimension stands for the outputs.</param>
    /// <param name="bytes">What <see cref="ToBytes"/> returned.</param>
    /// <param name="scales">The scales.</param>
    /// <returns>The same weights.</returns>
    public static PackedWeights FromBytes(NumberType type, int[] shape, bool outputsLast, byte[] bytes, float[] scales) {
        if (shape.Length < 2) {
            throw new ArgumentException("Packed weights have at least two dimensions.", nameof(shape));
        }
        int count = Kernels.Count(shape), rows = shape[0], length = count / Math.Max(1, rows), outputs = outputsLast ? shape[^1] : rows;
        (int wantedBytes, int wantedScales) = type switch {
            NumberType.Float16 or NumberType.BFloat16 => (2 * count, 0),
            NumberType.Int8 => (count, outputs),
            NumberType.Ternary => (rows * ((length + 3) / 4), outputs),
            NumberType.Int4 or NumberType.Nf4 => (rows * ((length + 1) / 2), rows * ((length + BlockOf(type) - 1) / BlockOf(type))),
            _ => throw new ArgumentException($"{type} is not a packed type.", nameof(type))
        };
        if (bytes.Length != wantedBytes || scales.Length != wantedScales) {
            throw new ArgumentException($"{type} weights shaped [{string.Join(", ", shape)}] need {wantedBytes} bytes and {wantedScales} scales, got {bytes.Length} and {scales.Length}.", nameof(bytes));
        }
        return type is NumberType.Int8 ? new PackedWeights(type, shape, outputsLast, null, scales, new Int8Matrix(MemoryMarshal.Cast<byte, sbyte>(bytes), shape, outputsLast))
            : new PackedWeights(type, shape, outputsLast, bytes, scales);
    }

    /// <summary>The stored numbers row by row, without the scales.</summary>
    /// <returns>Bytes for <see cref="FromBytes"/>.</returns>
    public byte[] ToBytes() {
        if (data is not null) {
            return [.. data];
        }
        byte[] bytes = new byte[Kernels.Count(shape)];
        for (int i = 0; i < bytes.Length; i++) {
            bytes[i] = (byte) Matrix!.CodeAt(i);
        }
        return bytes;
    }

    /// <summary>Turns the numbers back into 32-bit floats.</summary>
    /// <returns>A tensor with the shape of the weight.</returns>
    public Tensor Unpack() {
        float[] values = new float[Kernels.Count(shape)];
        int length = RowLength;
        Kernels.Split(Rows, values.Length, (start, end) => {
            for (int row = start; row < end; row++) {
                UnpackRow(row, values.AsSpan(row * length, length));
            }
        });
        return new Tensor(values, shape);
    }

    /// <summary>Unpacks one entry of the first dimension, such as one token of an embedding table.</summary>
    /// <param name="row">Index in the first dimension.</param>
    /// <param name="target">Receives the values.</param>
    public void UnpackRow(int row, Span<float> target) {
        int length = RowLength;
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint) row, (uint) Rows, nameof(row));
        if (target.Length != length) {
            throw new ArgumentException($"A row has {length} values, not {target.Length}.", nameof(target));
        }
        switch (Type) {
            case NumberType.Float16:
                HalfToFloat(MemoryMarshal.Cast<byte, ushort>(data.AsSpan(2 * row * length, 2 * length)), target);
                break;
            case NumberType.BFloat16:
                ReadOnlySpan<ushort> upper = MemoryMarshal.Cast<byte, ushort>(data.AsSpan(2 * row * length, 2 * length));
                for (int i = 0; i < length; i++) {
                    target[i] = BitConverter.UInt32BitsToSingle((uint) upper[i] << 16);
                }
                break;
            case NumberType.Int8:
                Matrix!.UnpackRow(row, scales, target);
                break;
            case NumberType.Ternary: {
                ReadOnlySpan<byte> own = data.AsSpan(row * ((length + 3) / 4), (length + 3) / 4);
                for (int i = 0; i < length; i++) {
                    target[i] = ((own[i / 4] >> 2 * (i % 4) & 3) - 1) * scales[OutputsLast ? i % shape[^1] : row];
                }
                break;
            }
            default: {
                int block = BlockOf(Type), blocks = (length + block - 1) / block;
                ReadOnlySpan<byte> own = data.AsSpan(row * ((length + 1) / 2), (length + 1) / 2);
                Span<float> table = stackalloc float[16];
                for (int first = 0; first < length; first += block) {
                    float scale = scales[row * blocks + first / block];
                    for (int code = 0; code < 16; code++) {
                        table[code] = Type is NumberType.Int4 ? (code - 8) * scale : Nf4Codes[code] * scale;
                    }
                    int end = Math.Min(first + block, length), i = first;
                    for (; i + 1 < end; i += 2) {
                        int pair = own[i / 2];
                        target[i] = table[pair & 15];
                        target[i + 1] = table[pair >> 4];
                    }
                    if (i < end) {
                        target[i] = table[own[i / 2] & 15];
                    }
                }
                break;
            }
        }
    }

    static int BlockOf(NumberType type) => type is NumberType.Int4 ? Int4Block : Nf4Block;

    static int OutputOf(int index, int[] shape, bool outputsLast) => outputsLast ? index % shape[^1] : index / Math.Max(1, Kernels.Count(shape) / shape[0]);

    /// <summary>Facts about the numbers of one output.</summary>
    readonly record struct OutputSize(float Largest, float SmallestAboveZero, float Mean);

    /// <summary>One scale per output. Outputs that are all zero get 1.</summary>
    static float[] OutputScales(float[] numbers, int[] shape, bool outputsLast, Func<OutputSize, float> scale) {
        int outputs = outputsLast ? shape[^1] : shape[0];
        float[] largest = new float[outputs], smallest = new float[outputs];
        double[] sums = new double[outputs];
        Array.Fill(smallest, float.PositiveInfinity);
        for (int i = 0; i < numbers.Length; i++) {
            int output = OutputOf(i, shape, outputsLast);
            float size = MathF.Abs(numbers[i]);
            largest[output] = MathF.Max(largest[output], size);
            smallest[output] = size > 0 ? MathF.Min(smallest[output], size) : smallest[output];
            sums[output] += size;
        }
        double each = Math.Max(1, numbers.Length / Math.Max(1, outputs));
        return [.. Enumerable.Range(0, outputs).Select(output => scale(new OutputSize(largest[output], smallest[output], (float) (sums[output] / each)))).Select(value => value > 0 ? value : 1)];
    }

    static int NearestNf4(float value) {
        int best = 0;
        for (int i = 1; i < Nf4Codes.Length; i++) {
            best = MathF.Abs(Nf4Codes[i] - value) < MathF.Abs(Nf4Codes[best] - value) ? i : best;
        }
        return best;
    }

    /// <summary>The upper half of a float, rounded to the nearest, with ties to even.</summary>
    static ushort ToBFloat(float value) {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        return float.IsNaN(value) ? (ushort) 0x7FC0 : (ushort) (bits + 0x7FFF + (bits >> 16 & 1) >> 16);
    }

    /// <summary>Converts blocks of 16-bit floats with ordinary integer steps. A multiplication shifts the exponent, which is also right for the tiniest numbers.</summary>
    static void HalfToFloat(ReadOnlySpan<ushort> source, Span<float> target) {
        int i = 0, width = Vector<ushort>.Count;
        Vector<float> shift = new(BitConverter.UInt32BitsToSingle(239u << 23)), tooLarge = new(65536f);         // 2 to the power of 112
        for (; i <= source.Length - width; i += width) {
            Vector.Widen(new Vector<ushort>(source[i..]), out Vector<uint> low, out Vector<uint> high);
            Convert(low).CopyTo(target[i..]);
            Convert(high).CopyTo(target[(i + width / 2)..]);
        }
        for (; i < source.Length; i++) {
            target[i] = (float) BitConverter.UInt16BitsToHalf(source[i]);
        }

        Vector<float> Convert(Vector<uint> half) {
            Vector<float> value = Vector.AsVectorSingle(Vector.ShiftLeft(half & new Vector<uint>(0x7FFF), 13)) * shift;
            Vector<uint> special = Vector.AsVectorUInt32(Vector.GreaterThanOrEqual(value, tooLarge)) & new Vector<uint>(0x7F800000);
            return Vector.AsVectorSingle(Vector.AsVectorUInt32(value) | special | Vector.ShiftLeft(half & new Vector<uint>(0x8000), 16));
        }
    }
}
