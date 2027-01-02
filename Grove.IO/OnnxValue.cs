using Grove.Core;

namespace Grove.IO;

/// <summary>
/// A value while an ONNX network runs. Whole numbers that come from shapes and from the file stay 64-bit numbers, because floats would round large ones.
/// Those that depend on the input are tensors, so that Grove can follow them.
/// </summary>
sealed class OnnxValue {
    private readonly long[]? numbers;
    /// <summary>Numbers of 8 bits, signed ones with their usual bits. Weights in the order for multiplying take their place, so that they are not in memory twice.</summary>
    private byte[]? codes;
    private OnnxWeights? weights;
    /// <summary>The same for weights with 4 bits, and the scales they were packed with.</summary>
    private (OnnxValue Scales, bool IsExact, PackedWeights Weights)? blocks;
    /// <summary>What the 8-bit numbers were calculated from. Empty if they do not depend on the input.</summary>
    private readonly Tensor[] sources = [];
    private readonly Lock own = new();
    private Tensor? tensor;

    public OnnxValue(Tensor tensor, OnnxKind kind = OnnxKind.Real) {
        (this.tensor, Kind, Shape) = (tensor, kind, tensor.Shape);
    }

    public OnnxValue(long[] numbers, int[] shape, OnnxKind kind = OnnxKind.Whole) {
        (this.numbers, Kind, Shape) = (numbers, kind, shape);
    }

    /// <summary>Whole numbers of 8 bits.</summary>
    /// <param name="codes">The numbers, signed ones with their usual bits.</param>
    /// <param name="shape">Size of each dimension.</param>
    /// <param name="isSigned">Whether they go from -128 to 127 instead of from 0 to 255.</param>
    /// <param name="sources">The tensors that they depend on.</param>
    public OnnxValue(byte[] codes, int[] shape, bool isSigned, params Tensor[] sources) {
        (this.codes, Kind, Shape, this.sources, Type) = (codes, OnnxKind.Whole, shape, sources, isSigned ? OnnxReader.SignedByte : OnnxReader.UnsignedByte);
    }

    public OnnxKind Kind { get; }

    /// <summary>Number type of the format for whole numbers, or 0 if it is not known.</summary>
    public int Type { get; init; }

    /// <summary>How many bits the file uses for each of the small numbers: 8 or 4. In memory each has a byte.</summary>
    public int Bits { get; init; } = 8;

    /// <summary>Whether it is stored in the file, so that it is the same each time.</summary>
    public bool IsFixed { get; set; }

    /// <summary>Whether it is kept in 8 bits.</summary>
    public bool IsSmall => codes is not null || weights is not null || blocks is not null;

    /// <summary>The tensors that numbers of 8 bits depend on.</summary>
    public Tensor[] Sources => IsSmall ? sources : IsExact ? [] : [Tensor];

    /// <summary>The numbers in 8 bits, signed ones with their usual bits. Only if <see cref="IsSmall"/>.</summary>
    public byte[] Codes {
        get {
            lock (own) {
                return codes ?? weights?.Unpack() ?? OnnxBlocks.Unpack(blocks!.Value.Weights, Shape);
            }
        }
    }

    public int[] Shape { get; }

    public int Rank => Shape.Length;

    /// <summary>Whether it is kept as whole numbers.</summary>
    public bool IsExact => numbers is not null || IsSmall && sources.Length is 0;

    public Tensor Tensor => tensor ??= !IsSmall ? Tensor.FromArray(Array.ConvertAll(numbers!, number => (float) number), Shape)
        : Tensor.WithoutGradient(Tensor.FromArray(Type is OnnxReader.SignedByte ? Array.ConvertAll(Codes, code => (float) (sbyte) code) : Array.ConvertAll(Codes, code => (float) code), Shape), "QuantizeLinear", sources);

    /// <summary>The whole numbers.</summary>
    public long[] Numbers => numbers ?? (!IsSmall ? Array.ConvertAll(tensor!.ToArray(), value => (long) value) : Type is OnnxReader.SignedByte ? Array.ConvertAll(Codes, code => (long) (sbyte) code) : Array.ConvertAll(Codes, code => (long) code));

    /// <summary>The whole numbers as sizes or places. The largest 64-bit numbers mean "to the end", so they are only cut.</summary>
    public int[] Sizes => Array.ConvertAll(Numbers, number => (int) Math.Clamp(number, int.MinValue, int.MaxValue));

    /// <summary>The only number.</summary>
    public float Single => IsExact ? Numbers.Single() : Tensor.Reshape(-1).Item();

    /// <summary>The same numbers in another shape.</summary>
    public OnnxValue Reshape(int[] shape) => IsSmall ? new OnnxValue(Codes, shape, Type is OnnxReader.SignedByte, sources) : IsExact ? new OnnxValue(numbers!, shape, Kind) { Type = Type } : new OnnxValue(Tensor.Reshape(shape), Kind) { Type = Type };

    /// <summary>The same whole numbers with another number type.</summary>
    public OnnxValue As(int type) => Kind is not OnnxKind.Whole || type == Type ? this : IsExact ? new OnnxValue(Numbers, Shape, Kind) { Type = type } : new OnnxValue(Tensor, Kind) { Type = type };

    /// <summary>The same whole numbers in 8 bits.</summary>
    public OnnxValue ToSmall() {
        if (IsSmall) {
            return this;
        }
        long[] all = Numbers;
        bool isSigned = Type is OnnxReader.SignedByte || Type is not OnnxReader.UnsignedByte && all.Any(number => number < 0);
        return all.Any(number => isSigned ? number is < -128 or > 127 : number is < 0 or > 255) ? throw new ArgumentException("The numbers do not fit into 8 bits.")
            : new OnnxValue(Array.ConvertAll(all, number => (byte) number), Shape, isSigned, Sources);
    }

    /// <summary>The numbers as weights, arranged for fast multiplication. Those of the file are arranged only once. Only if <see cref="IsSmall"/>.</summary>
    /// <param name="groups">Number of equal parts along the first dimension.</param>
    /// <param name="outputsLast">True if the last dimension stands for the outputs, false for the first.</param>
    public OnnxWeights AsWeights(int groups, bool outputsLast) {
        lock (own) {
            if (weights is not null && weights.Fits(groups, outputsLast)) {
                return weights;
            }
            OnnxWeights arranged = new(Codes, Shape, Type is OnnxReader.SignedByte, groups, outputsLast);
            if (IsFixed) {
                (weights, codes) = (arranged, null);
            }
            return arranged;
        }
    }

    /// <summary>The numbers as weights with 4 bits. Those of the file are packed only once, and then take the place of the numbers.</summary>
    /// <param name="scales">The scales they belong to.</param>
    /// <param name="isExact">Whether products must not round their inputs.</param>
    /// <param name="pack">Packs them.</param>
    public PackedWeights AsBlocks(OnnxValue scales, bool isExact, Func<byte[], PackedWeights> pack) {
        lock (own) {
            if (blocks is (OnnxValue known, bool isKnownExact, PackedWeights packed) && known == scales && isKnownExact == isExact) {
                return packed;
            }
            PackedWeights fresh = pack(Codes);
            if (IsFixed && scales.IsFixed && blocks is null) {
                (blocks, weights, codes) = ((scales, isExact, fresh), null, null);
            }
            return fresh;
        }
    }

    /// <summary>Takes entries along a dimension.</summary>
    /// <param name="axis">The dimension.</param>
    /// <param name="places">The entries. Negative ones count from the end.</param>
    /// <param name="index">The value that the places come from, if there is one.</param>
    public OnnxValue Pick(int axis, int[] places, OnnxValue? index = null) {
        int size = Shape[axis];
        places = Array.ConvertAll(places, place => place < 0 ? place + size : place);
        int[] shape = [.. Shape];
        shape[axis] = places.Length;
        if (IsSmall) {
            return new OnnxValue(Copy(Codes), shape, Type is OnnxReader.SignedByte, index is { IsExact: false } ? [.. sources, index.Tensor] : sources);
        }
        if (!IsExact) {
            bool isRange = places.Length > 0 && places.Index().All(entry => entry.Item == places[0] + entry.Index);
            return new OnnxValue(isRange ? places.Length == size ? Tensor : Tensor.Slice(axis, places[0], places[^1] + 1) : places.Length is 0 ? Tensor.Zeros(shape) : Tensor.IndexSelect(axis, Tensor.FromArray(Array.ConvertAll(places, place => (float) place), places.Length)), Kind);
        }
        return new OnnxValue(Copy(numbers!), shape, Kind) { Type = Type };

        T[] Copy<T>(T[] all) {
            int inner = Count(Shape[(axis + 1)..]), outer = Count(Shape[..axis]);
            T[] result = new T[outer * places.Length * inner];
            for (int row = 0, target = 0; row < outer; row++) {
                foreach (int place in places) {
                    if (place < 0 || place >= size) {
                        throw new ArgumentException($"There is no entry {place} among {size}.");
                    }
                    Array.Copy(all, (row * size + place) * inner, result, target, inner);
                    target += inner;
                }
            }
            return result;
        }
    }

    /// <summary>Repeats dimensions of size 1.</summary>
    public OnnxValue Expand(int[] shape) {
        shape = Common(Shape, shape);
        return IsExact ? Combine(this, new OnnxValue(new long[Count(shape)], shape), (value, _) => value, Kind) : new OnnxValue(shape.AsSpan().SequenceEqual(Shape) ? Tensor : Tensor.Expand(shape), Kind);
    }

    /// <summary>Calculates with exact whole numbers, stretched to a common shape.</summary>
    public static OnnxValue Combine(OnnxValue first, OnnxValue second, Func<long, long, long> function, OnnxKind kind) {
        int[] shape = Common(first.Shape, second.Shape);
        long[] result = new long[Count(shape)];
        int[] a = Places(first.Shape, shape), b = Places(second.Shape, shape);
        long[] left = first.Numbers, right = second.Numbers;
        for (int i = 0; i < result.Length; i++) {
            result[i] = function(left[a[i]], right[b[i]]);
        }
        return new OnnxValue(result, shape, kind);
    }

    /// <summary>For each place in the common shape, the place in the smaller one.</summary>
    public static int[] Places(int[] own, int[] shape) {
        int[] places = new int[Count(shape)];
        int missing = shape.Length - own.Length, step = 1, inner = 1;
        for (int dim = shape.Length - 1; dim >= missing; dim--) {
            int size = own[dim - missing];
            for (int i = 0; size > 1 && i < places.Length; i++) {
                places[i] += i / inner % shape[dim] * step;
            }
            step *= size;
            inner *= shape[dim];
        }
        return places;
    }

    /// <summary>The shape that both can be stretched to.</summary>
    public static int[] Common(int[] first, int[] second) {
        int[] shape = new int[Math.Max(first.Length, second.Length)];
        for (int i = 1; i <= shape.Length; i++) {
            int a = i <= first.Length ? first[^i] : 1, b = i <= second.Length ? second[^i] : 1;
            shape[^i] = a == b || b is 1 ? a : a is 1 ? b : throw new ArgumentException($"[{string.Join(", ", first)}] and [{string.Join(", ", second)}] do not fit together.");
        }
        return shape;
    }

    public static int Count(int[] shape) => shape.Aggregate(1, (all, size) => checked(all * size));
}
