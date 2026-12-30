using Grove.Core;

namespace Grove.IO;

/// <summary>
/// A value while an ONNX network runs. Whole numbers that come from shapes and from the file stay 64-bit numbers, because floats would round large ones.
/// Those that depend on the input are tensors, so that Grove can follow them.
/// </summary>
sealed class OnnxValue {
    private readonly long[]? numbers;
    private Tensor? tensor;

    public OnnxValue(Tensor tensor, OnnxKind kind = OnnxKind.Real) {
        (this.tensor, Kind, Shape) = (tensor, kind, tensor.Shape);
    }

    public OnnxValue(long[] numbers, int[] shape, OnnxKind kind = OnnxKind.Whole) {
        (this.numbers, Kind, Shape) = (numbers, kind, shape);
    }

    public OnnxKind Kind { get; }

    public int[] Shape { get; }

    public int Rank => Shape.Length;

    /// <summary>Whether it is kept as whole numbers.</summary>
    public bool IsExact => numbers is not null;

    public Tensor Tensor => tensor ??= Tensor.FromArray(Array.ConvertAll(numbers!, number => (float) number), Shape);

    /// <summary>The whole numbers.</summary>
    public long[] Numbers => numbers ?? Array.ConvertAll(tensor!.ToArray(), value => (long) value);

    /// <summary>The whole numbers as sizes or places. The largest 64-bit numbers mean "to the end", so they are only cut.</summary>
    public int[] Sizes => Array.ConvertAll(Numbers, number => (int) Math.Clamp(number, int.MinValue, int.MaxValue));

    /// <summary>The only number.</summary>
    public float Single => IsExact ? numbers!.Single() : tensor!.Reshape(-1).Item();

    /// <summary>The same numbers in another shape.</summary>
    public OnnxValue Reshape(int[] shape) => IsExact ? new OnnxValue(numbers!, shape, Kind) : new OnnxValue(Tensor.Reshape(shape), Kind);

    /// <summary>Takes entries along a dimension.</summary>
    public OnnxValue Pick(int axis, int[] places) {
        int size = Shape[axis];
        places = Array.ConvertAll(places, place => place < 0 ? place + size : place);
        int[] shape = [.. Shape];
        shape[axis] = places.Length;
        if (!IsExact) {
            bool isRange = places.Length > 0 && places.Index().All(entry => entry.Item == places[0] + entry.Index);
            return new OnnxValue(isRange ? places.Length == size ? Tensor : Tensor.Slice(axis, places[0], places[^1] + 1) : places.Length is 0 ? Tensor.Zeros(shape) : Tensor.IndexSelect(axis, Tensor.FromArray(Array.ConvertAll(places, place => (float) place), places.Length)), Kind);
        }
        int inner = Count(Shape[(axis + 1)..]), outer = Count(Shape[..axis]);
        long[] result = new long[outer * places.Length * inner];
        for (int row = 0, target = 0; row < outer; row++) {
            foreach (int place in places) {
                Array.Copy(numbers!, (row * size + place) * inner, result, target, inner);
                target += inner;
            }
        }
        return new OnnxValue(result, shape, Kind);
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
        for (int i = 0; i < result.Length; i++) {
            result[i] = function(first.numbers![a[i]], second.numbers![b[i]]);
        }
        return new OnnxValue(result, shape, kind);
    }

    /// <summary>For each place in the common shape, the place in the smaller one.</summary>
    static int[] Places(int[] own, int[] shape) {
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
