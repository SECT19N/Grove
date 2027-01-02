using Grove.Core;
using Grove.Nn;

namespace Grove.IO;

/// <summary>Calculates one step of a file.</summary>
/// <param name="inputs">Its inputs. Null for one that is left out.</param>
/// <returns>Its outputs.</returns>
delegate OnnxValue[] OnnxOperation(OnnxValue?[] inputs);

/// <summary>What the operations of ONNX mean. To add one, add it to the list. Settings that Grove cannot do are refused while the file is loaded, not later.</summary>
static class OnnxOperations {
    /// <summary>Makes the calculation for a step.</summary>
    /// <param name="step">The step.</param>
    /// <param name="version">Version of the operations in the file.</param>
    /// <returns>The calculation, or null if the operation is not known.</returns>
    public static OnnxOperation? Find(OnnxStep step, int version)
        => OnnxRuntimeOperations.Find(step) is OnnxOperation own ? own : step.Domain is "" && All.TryGetValue(step.Kind, out Func<OnnxStep, int, OnnxOperation>? create) ? step.Settings.Values.Any(value => value is NotSupportedException) ? throw new NotSupportedException("a setting that Grove cannot read") : create(step, version) : null;

    /// <summary>Names of the inputs that belong to the calculation and are not learned, such as scales and tables for positions.</summary>
    public static IEnumerable<string> FixedInputs(OnnxStep step) => step.Inputs.Where((name, index) => name.Length > 0 && step.Kind switch {
        "QuantizeLinear" or "DequantizeLinear" => index is 1, "QLinearMatMul" or "QLinearConv" or "QLinearAdd" or "QLinearMul" => index is 1 or 4 or 6, "QLinearSigmoid" or "QLinearAveragePool" or "QLinearGlobalAveragePool" => index is 1 or 3,
        "QLinearConcat" => index is 0 || index % 3 is 0, "MatMulIntegerToFloat" => index is 2 or 3, "DynamicQuantizeMatMul" => index is 2, "MatMulNBits" or "GatherBlockQuantized" => index is 2 or 3,
        "GroupQueryAttention" => index is 7 or 8, "RotaryEmbedding" => index is 2 or 3, _ => false
    });

    static readonly Dictionary<string, Func<OnnxStep, int, OnnxOperation>> All = new() {
        // Number by number, with one input
        ["Abs"] = Exact(value => value.Abs(), Math.Abs), ["Neg"] = Exact(value => -value, value => -value), ["Sign"] = Exact(value => value.Sign(), value => Math.Sign(value)),
        ["Exp"] = Real(value => value.Exp()), ["Log"] = Real(value => value.Log()), ["Sqrt"] = Real(value => value.Sqrt()), ["Reciprocal"] = Real(value => 1f / value), ["Erf"] = Real(value => value.Erf()),
        ["Sin"] = Real(value => value.Sin()), ["Cos"] = Real(value => value.Cos()), ["Tan"] = Real(value => value.Tan()), ["Tanh"] = Real(value => value.Tanh()),
        ["Sinh"] = Real(value => 0.5f * (value.Exp() - (-value).Exp())), ["Cosh"] = Real(value => 0.5f * (value.Exp() + (-value).Exp())),
        ["Floor"] = Real(value => value.Floor()), ["Ceil"] = Real(value => value.Ceil()), ["Round"] = Real(value => value.Round()),
        ["Sigmoid"] = Real(value => value.Sigmoid()), ["Relu"] = Real(Activations.Relu), ["Softplus"] = Real(value => value.Softplus()), ["Softsign"] = Real(Activations.Softsign), ["HardSwish"] = Real(Activations.HardSwish), ["Mish"] = Real(Activations.Mish),
        ["LeakyRelu"] = Real(step => step.Real("alpha", 0.01f), (value, alpha) => Activations.LeakyRelu(value, alpha)), ["Elu"] = Real(step => step.Real("alpha", 1), (value, alpha) => Activations.Elu(value, alpha)),
        ["Celu"] = Real(step => step.Real("alpha", 1), (value, alpha) => Activations.Celu(value, alpha)),
        ["Selu"] = Real(step => (Alpha: step.Real("alpha", 1.6732632f), Gamma: step.Real("gamma", 1.050701f)), (value, set) => set.Gamma * Activations.Elu(value, set.Alpha)),
        ["HardSigmoid"] = Real(step => (Alpha: step.Real("alpha", 0.2f), Beta: step.Real("beta", 0.5f)), (value, set) => (value * set.Alpha + set.Beta).Clamp(0, 1)),
        ["Gelu"] = Real(step => step.Text("approximate", "none") is "tanh", (value, isFast) => isFast ? Activations.GeluTanh(value) : Activations.Gelu(value)),
        ["IsNaN"] = (_, _) => inputs => [new OnnxValue(inputs[0]!.Tensor.IsNan(), OnnxKind.Truth)],
        ["Not"] = (_, _) => inputs => [inputs[0]!.IsExact ? new OnnxValue(Array.ConvertAll(inputs[0]!.Numbers, value => 1 - value), inputs[0]!.Shape, OnnxKind.Truth) : new OnnxValue(1f - inputs[0]!.Tensor, OnnxKind.Truth)],
        ["Identity"] = (_, _) => inputs => [inputs[0]!],
        ["Dropout"] = (_, _) => inputs => [inputs[0]!, new OnnxValue(Array.ConvertAll(new long[OnnxValue.Count(inputs[0]!.Shape)], _ => 1L), inputs[0]!.Shape, OnnxKind.Truth)],
        ["Cast"] = (step, _) => CastTo(OnnxReader.KindOf(step.Whole("to", 0)), step.Whole("to", 0)), ["CastLike"] = (_, _) => inputs => CastTo(inputs[1]!.Kind, inputs[1]!.Type)([inputs[0]]), ["Clip"] = (step, _) => Clip(step),

        // Number by number, with several inputs
        ["Add"] = Pairs((a, b) => a + b, (a, b) => a + b), ["Sub"] = Pairs((a, b) => a - b, (a, b) => a - b), ["Mul"] = Pairs((a, b) => a * b, (a, b) => a * b), ["Div"] = (_, _) => inputs => [Divide(inputs[0]!, inputs[1]!)],
        ["Max"] = Pairs((a, b) => a.Maximum(b), Math.Max), ["Min"] = Pairs((a, b) => a.Minimum(b), Math.Min), ["Sum"] = Pairs((a, b) => a + b, (a, b) => a + b), ["Pow"] = (_, _) => inputs => [Power(inputs[0]!, inputs[1]!)],
        ["Mean"] = (_, _) => inputs => [new OnnxValue(inputs.Select(input => input!.Tensor).Aggregate((a, b) => a + b) / inputs.Length)], ["Mod"] = (step, _) => Remainder(step.Whole("fmod", 0) is 1),
        ["Equal"] = Compare((a, b) => a.Eq(b), (a, b) => a == b), ["Greater"] = Compare((a, b) => a.Gt(b), (a, b) => a > b), ["GreaterOrEqual"] = Compare((a, b) => a.Ge(b), (a, b) => a >= b),
        ["Less"] = Compare((a, b) => a.Lt(b), (a, b) => a < b), ["LessOrEqual"] = Compare((a, b) => a.Le(b), (a, b) => a <= b),
        ["And"] = Compare((a, b) => a * b, (a, b) => (a & b) is not 0), ["Or"] = Compare((a, b) => a.Maximum(b), (a, b) => (a | b) is not 0), ["Xor"] = Compare((a, b) => (a - b).Abs(), (a, b) => a != b),
        ["Where"] = (_, _) => inputs => [Choose(inputs[0]!, inputs[1]!, inputs[2]!)], ["PRelu"] = (_, _) => inputs => [new OnnxValue(Activations.PRelu(inputs[0]!.Tensor, inputs[1]!.Tensor))],

        // Shapes
        ["Shape"] = (step, _) => inputs => {
            long[] all = Array.ConvertAll(inputs[0]!.Shape, size => (long) size);
            long[] part = all[Place(step.Whole("start", 0))..Place(step.Whole("end", all.Length))];
            return [new OnnxValue(part, [part.Length])];

            int Place(int place) => Math.Clamp(place < 0 ? place + all.Length : place, 0, all.Length);
        },
        ["Size"] = (_, _) => inputs => [new OnnxValue([OnnxValue.Count(inputs[0]!.Shape)], [])],
        ["Reshape"] = (step, _) => Once(inputs => [Reshape(inputs[0]!, inputs.Length > 1 ? inputs[1]!.Sizes : step.Wholes("shape")!, step.Whole("allowzero", 0) is 1)]),
        ["Flatten"] = (step, _) => inputs => {
            int axis = step.Whole("axis", 1);
            axis = axis < 0 ? axis + inputs[0]!.Rank : axis;
            return [inputs[0]!.Reshape([OnnxValue.Count(inputs[0]!.Shape[..axis]), OnnxValue.Count(inputs[0]!.Shape[axis..])])];
        },
        ["Squeeze"] = (step, _) => inputs => {
            int[]? axes = Axes(step, inputs, 1, inputs[0]!.Rank);
            return [inputs[0]!.Reshape([.. inputs[0]!.Shape.Where((size, dim) => axes is null ? size is not 1 : !axes.Contains(dim))])];
        },
        ["Unsqueeze"] = (step, _) => inputs => {
            int count = (inputs.Length > 1 ? inputs[1]!.Sizes : step.Wholes("axes")!).Length + inputs[0]!.Rank;
            int[] axes = Axes(step, inputs, 1, count)!;
            Queue<int> rest = new(inputs[0]!.Shape);
            return [inputs[0]!.Reshape([.. Enumerable.Range(0, count).Select(dim => axes.Contains(dim) ? 1 : rest.Dequeue())])];
        },
        ["Transpose"] = (step, _) => Transpose(step),
        ["Expand"] = (_, _) => inputs => [inputs[0]!.Expand(inputs[1]!.Sizes)],
        ["Tile"] = (_, _) => inputs => [inputs[1]!.Sizes.Index().Aggregate(inputs[0]!, (value, repeat) => repeat.Item is 1 ? value : value.Pick(repeat.Index, [.. Enumerable.Range(0, repeat.Item).SelectMany(_ => Enumerable.Range(0, value.Shape[repeat.Index]))]))],
        ["Concat"] = (step, _) => inputs => [Join([.. inputs.Select(input => input!)], step.Whole("axis", 0))],
        ["Split"] = (step, _) => inputs => Split(step, inputs), ["Slice"] = (step, _) => inputs => [Slice(step, inputs)], ["Pad"] = (step, _) => Pad(step),
        ["DepthToSpace"] = (step, _) => DepthToSpace(step.Whole("blocksize", 1), step.Text("mode", "DCR") is "CRD"),
        ["SpaceToDepth"] = (step, _) => inputs => {
            int size = step.Whole("blocksize", 1);
            int[] s = inputs[0]!.Shape;
            return [new OnnxValue(inputs[0]!.Tensor.Reshape(s[0], s[1], s[2] / size, size, s[3] / size, size).Permute(0, 3, 5, 1, 2, 4).Reshape(s[0], s[1] * size * size, s[2] / size, s[3] / size))];
        },

        // Making and picking values
        ["Constant"] = (step, _) => {
            OnnxValue value = step.Settings.FirstOrDefault() is { Key: not null } setting ? setting.Value switch {
                OnnxConstant { Reals: float[] reals } own => new OnnxValue(Tensor.FromArray(reals, own.Shape)), OnnxConstant own => own.ToValue(), float real => new OnnxValue(Tensor.FromArray([real])),
                long whole => new OnnxValue([whole], []), float[] reals => new OnnxValue(Tensor.FromArray(reals, reals.Length)), long[] wholes => new OnnxValue(wholes, [wholes.Length]), _ => throw new NotSupportedException($"the setting {setting.Key}")
            } : throw new NotSupportedException("no value");
            return _ => [value];
        },
        ["ConstantOfShape"] = (step, _) => inputs => {
            int[] shape = inputs[0]!.Sizes;
            return [step.Settings.GetValueOrDefault("value") is OnnxConstant { Reals: null } own ? new OnnxValue(Array.ConvertAll(new long[OnnxValue.Count(shape)], _ => own.ToValue().Numbers[0]), shape, own.Kind) { Type = own.Type }
                : new OnnxValue(Tensor.Full(step.Settings.GetValueOrDefault("value") is OnnxConstant { Reals: float[] real } ? real[0] : 0, shape))];
        },
        ["Range"] = (_, _) => inputs => [Range(inputs[0]!, inputs[1]!, inputs[2]!)],
        ["Trilu"] = (step, _) => inputs => {
            int diagonal = inputs.Length > 1 && inputs[1] is not null ? inputs[1]!.Sizes[0] : 0;
            return [new OnnxValue(step.Whole("upper", 1) is 1 ? inputs[0]!.Tensor.Triu(diagonal) : inputs[0]!.Tensor.Tril(diagonal), inputs[0]!.Kind)];
        },
        ["Gather"] = (step, _) => inputs => [Gather(inputs[0]!, inputs[1]!, step.Whole("axis", 0))],
        ["GatherElements"] = (step, _) => inputs => [new OnnxValue(inputs[0]!.Tensor.Gather(step.Whole("axis", 0), Positive(inputs[1]!, inputs[0]!.Shape[Dim(step.Whole("axis", 0), inputs[0]!.Rank)])), inputs[0]!.Kind)],
        ["GatherND"] = (step, _) => step.Whole("batch_dims", 0) is not 0 ? throw new NotSupportedException("batch_dims") : inputs => {
            (Tensor rows, int[] lead, int[] rest) = Rows(inputs[0]!.Shape, inputs[1]!);
            return [new OnnxValue(inputs[0]!.Tensor.Reshape(-1, OnnxValue.Count(rest)).IndexSelect(0, rows).Reshape([.. lead, .. rest]), inputs[0]!.Kind)];
        },
        ["ScatterND"] = (step, version) => step.Text("reduction", "none") is not "none" ? throw new NotSupportedException("reduction") : inputs => {
            (Tensor rows, _, int[] rest) = Rows(inputs[0]!.Shape, inputs[1]!);
            int size = OnnxValue.Count(rest), count = rows.Size(0);
            Tensor flat = inputs[0]!.Tensor.Reshape(-1, size), index = rows.Unsqueeze(1).Expand(count, size);
            return [new OnnxValue(Replace(flat, 0, index, inputs[2]!.Tensor.Reshape(count, size)).Reshape(inputs[0]!.Shape), inputs[0]!.Kind)];
        },
        ["ScatterElements"] = (step, _) => step.Text("reduction", "none") is not ("none" or "add") ? throw new NotSupportedException("reduction") : inputs => {
            int axis = Dim(step.Whole("axis", 0), inputs[0]!.Rank);
            Tensor index = Positive(inputs[1]!, inputs[0]!.Shape[axis]);
            return [new OnnxValue(step.Text("reduction", "none") is "add" ? inputs[0]!.Tensor.ScatterAdd(axis, index, inputs[2]!.Tensor) : Replace(inputs[0]!.Tensor, axis, index, inputs[2]!.Tensor), inputs[0]!.Kind)];
        },
        ["OneHot"] = (step, _) => inputs => {
            int classes = inputs[1]!.Sizes[0], axis = step.Whole("axis", -1), rank = inputs[0]!.Rank + 1;
            Tensor picked = Positive(inputs[0]!, classes).OneHot(classes);
            Tensor offOn = inputs[2]!.Tensor;
            Tensor result = offOn.Slice(0, 0, 1) + picked * (offOn.Slice(0, 1, 2) - offOn.Slice(0, 0, 1));
            List<int> order = [.. Enumerable.Range(0, rank - 1)];
            order.Insert(Dim(axis, rank), rank - 1);
            return [new OnnxValue(result.Permute([.. order]), inputs[2]!.Kind)];
        },
        ["NonZero"] = (_, _) => inputs => {
            int[] shape = inputs[0]!.Shape;
            int[] found = [.. inputs[0]!.Tensor.ToArray().Index().Where(entry => entry.Item is not 0).Select(entry => entry.Index)];
            return [new OnnxValue([.. Enumerable.Range(0, shape.Length).SelectMany(dim => found.Select(place => (long) (place / OnnxValue.Count(shape[(dim + 1)..]) % shape[dim])))], [shape.Length, found.Length])];
        },
        ["TopK"] = (step, _) => inputs => {
            int k = inputs.Length > 1 ? inputs[1]!.Sizes[0] : step.Whole("k", 1), axis = step.Whole("axis", -1);
            (Tensor values, Tensor places) = step.Whole("largest", 1) is 1 ? inputs[0]!.Tensor.TopK(k, axis) : (-inputs[0]!.Tensor).TopK(k, axis);
            return [new OnnxValue(step.Whole("largest", 1) is 1 ? values : -values, inputs[0]!.Kind), new OnnxValue(places, OnnxKind.Whole)];
        },
        ["ArgMax"] = (step, _) => Best(step, (value, axis, keeps) => value.Argmax(axis, keeps)), ["ArgMin"] = (step, _) => Best(step, (value, axis, keeps) => value.Argmin(axis, keeps)),

        // Summing up
        ["ReduceSum"] = Reduce((value, axes) => value.Sum(axes, true), values => values.Sum()), ["ReduceMean"] = Reduce((value, axes) => value.Mean(axes, true)),
        ["ReduceMax"] = Reduce((value, axes) => axes.Aggregate(value, (all, axis) => all.Max(axis, true)), values => values.Max()), ["ReduceMin"] = Reduce((value, axes) => axes.Aggregate(value, (all, axis) => all.Min(axis, true)), values => values.Min()),
        ["ReduceProd"] = Reduce((value, axes) => axes.Aggregate(value, (all, axis) => all.Prod(axis, true)), values => values.Aggregate(1L, (a, b) => a * b)),
        ["ReduceL1"] = Reduce((value, axes) => value.Abs().Sum(axes, true)), ["ReduceL2"] = Reduce((value, axes) => value.Square().Sum(axes, true).Sqrt()), ["ReduceSumSquare"] = Reduce((value, axes) => value.Square().Sum(axes, true)),
        ["ReduceLogSum"] = Reduce((value, axes) => value.Sum(axes, true).Log()), ["ReduceLogSumExp"] = Reduce((value, axes) => {
            Tensor most = axes.Aggregate(value, (all, axis) => all.Max(axis, true)).Detach();
            return (value - most).Exp().Sum(axes, true).Log() + most;
        }),
        ["CumSum"] = (step, _) => inputs => {
            int axis = Dim(inputs[1]!.Sizes[0], inputs[0]!.Rank);
            bool isBackward = step.Whole("reverse", 0) is 1;
            Tensor value = isBackward ? inputs[0]!.Tensor.Flip(axis) : inputs[0]!.Tensor, sum = value.CumSum(axis);
            sum = step.Whole("exclusive", 0) is 1 ? sum - value : sum;
            return [new OnnxValue(isBackward ? sum.Flip(axis) : sum, inputs[0]!.Kind)];
        },

        // Layers
        ["MatMul"] = (_, _) => inputs => [new OnnxValue(Multiply(inputs[0]!.Tensor, inputs[1]!.Tensor))],
        ["Gemm"] = (step, _) => inputs => {
            Tensor a = step.Whole("transA", 0) is 1 ? inputs[0]!.Tensor.T : inputs[0]!.Tensor, b = step.Whole("transB", 0) is 1 ? inputs[1]!.Tensor.T : inputs[1]!.Tensor;
            Tensor product = Scale(a.MatMul(b), step.Real("alpha", 1));
            return [new OnnxValue(inputs.Length > 2 && inputs[2] is OnnxValue shift ? product + Scale(shift.Tensor, step.Real("beta", 1)) : product)];
        },
        ["QuantizeLinear"] = (step, _) => OnnxRounding.Quantize(step), ["DequantizeLinear"] = (step, _) => OnnxRounding.Dequantize(step), ["DynamicQuantizeLinear"] = (_, _) => OnnxRounding.QuantizeByRange,
        ["MatMulInteger"] = (_, _) => OnnxRounding.Multiply, ["ConvInteger"] = (step, _) => OnnxRounding.Convolve(step),
        ["QLinearMatMul"] = (_, _) => OnnxRounding.MultiplyAndRound, ["QLinearConv"] = (step, _) => OnnxRounding.ConvolveAndRound(step),
        ["Einsum"] = (step, _) => {
            string pattern = step.Text("equation", "").Replace(" ", "");
            if (pattern.Contains('.')) {
                throw new NotSupportedException("'...' in its pattern");
            }
            if (!pattern.Contains("->")) {
                pattern += "->" + string.Concat(pattern.Where(char.IsLetter).GroupBy(letter => letter).Where(group => group.Count() is 1).Select(group => group.Key).Order());
            }
            return inputs => [new OnnxValue(Einsum.Apply(pattern, [.. inputs.Select(input => input!.Tensor)]))];
        },
        ["Softmax"] = (step, version) => OverAxis(step, version, Activations.Softmax), ["LogSoftmax"] = (step, version) => OverAxis(step, version, Activations.LogSoftmax),
        ["Conv"] = (step, _) => Convolve(step), ["ConvTranspose"] = (step, _) => ConvolveTransposed(step), ["MaxPool"] = (step, _) => MaxPool(step), ["AveragePool"] = (step, _) => AveragePool(step),
        ["GlobalAveragePool"] = Real(value => value.Mean([.. Enumerable.Range(2, value.Rank - 2)], true)), ["GlobalMaxPool"] = Real(value => Enumerable.Range(2, value.Rank - 2).Aggregate(value, (all, axis) => all.Max(axis, true))),
        ["BatchNormalization"] = (step, _) => step.Whole("training_mode", 0) is 1 ? throw new NotSupportedException("training_mode") : inputs => {
            Tensor Part(int index) => PerChannel(inputs[index]!.Tensor, inputs[0]!.Rank);
            return [new OnnxValue((inputs[0]!.Tensor - Part(3)) / (Part(4) + step.Real("epsilon", 1e-5f)).Sqrt() * Part(1) + Part(2))];
        },
        ["InstanceNormalization"] = (step, _) => inputs => [new OnnxValue(Norms.InstanceNorm(inputs[0]!.Tensor, PerChannel(inputs[1]!.Tensor, inputs[0]!.Rank), PerChannel(inputs[2]!.Tensor, inputs[0]!.Rank), step.Real("epsilon", 1e-5f)))],
        ["GroupNormalization"] = (step, version) => inputs => {
            int groups = step.Whole("num_groups", 1), channels = inputs[0]!.Shape[1];
            // Before version 21, there was one number for each group.
            Tensor Stretch(Tensor value) => PerChannel(version < 21 && value.Size(0) != channels ? value.RepeatInterleave(channels / groups, 0) : value, inputs[0]!.Rank);
            return [new OnnxValue(Norms.GroupNorm(inputs[0]!.Tensor, groups, Stretch(inputs[1]!.Tensor), Stretch(inputs[2]!.Tensor), step.Real("epsilon", 1e-5f)))];
        },
        ["LayerNormalization"] = (step, _) => step.Uses(1) || step.Uses(2) ? throw new NotSupportedException("more than one output") : inputs => {
            Tensor value = inputs[0]!.Tensor;
            int[] axes = [.. Enumerable.Range(0, value.Rank).Skip(Dim(step.Whole("axis", -1), value.Rank))];
            Tensor centered = value - value.Mean(axes, true);
            Tensor normed = centered / (centered.Square().Mean(axes, true) + step.Real("epsilon", 1e-5f)).Sqrt() * inputs[1]!.Tensor;
            return [new OnnxValue(inputs.Length > 2 && inputs[2] is OnnxValue shift ? normed + shift.Tensor : normed)];
        },
        ["LpNormalization"] = Real(step => (Axis: step.Whole("axis", -1), IsFirst: step.Whole("p", 2) is 1), (value, set) => value / (set.IsFirst ? value.Abs().Sum(set.Axis, true) : value.Square().Sum(set.Axis, true).Sqrt())),
        ["Resize"] = (step, version) => Resize(step, version), ["Upsample"] = (step, version) => Resize(step, version)
    };

    // How to make a calculation from a short formula

    static Func<OnnxStep, int, OnnxOperation> Real(Func<Tensor, Tensor> function) => (_, _) => inputs => [new OnnxValue(function(inputs[0]!.Tensor))];

    static Func<OnnxStep, int, OnnxOperation> Real<TSettings>(Func<OnnxStep, TSettings> read, Func<Tensor, TSettings, Tensor> function) => (step, _) => {
        TSettings settings = read(step);
        return inputs => [new OnnxValue(function(inputs[0]!.Tensor, settings))];
    };

    static Func<OnnxStep, int, OnnxOperation> Exact(Func<Tensor, Tensor> function, Converter<long, long> whole)
        => (_, _) => inputs => [inputs[0]!.IsExact ? new OnnxValue(Array.ConvertAll(inputs[0]!.Numbers, whole), inputs[0]!.Shape, inputs[0]!.Kind) : new OnnxValue(function(inputs[0]!.Tensor), inputs[0]!.Kind)];

    static Func<OnnxStep, int, OnnxOperation> Pairs(Func<Tensor, Tensor, Tensor> function, Func<long, long, long> whole)
        => (_, _) => inputs => [inputs.Select(input => input!).Aggregate((a, b) => a.IsExact && b.IsExact ? OnnxValue.Combine(a, b, whole, a.Kind) : new OnnxValue(function(a.Tensor, b.Tensor), a.Kind))];

    static Func<OnnxStep, int, OnnxOperation> Compare(Func<Tensor, Tensor, Tensor> function, Func<long, long, bool> whole) => (_, _) => inputs => {
        (OnnxValue a, OnnxValue b) = (inputs[0]!, inputs[1]!);
        return [a.IsExact && b.IsExact ? OnnxValue.Combine(a, b, (c, d) => whole(c, d) ? 1 : 0, OnnxKind.Truth) : new OnnxValue(function(a.Tensor, b.Tensor), OnnxKind.Truth)];
    };

    static Func<OnnxStep, int, OnnxOperation> Reduce(Func<Tensor, int[], Tensor> function, Func<IEnumerable<long>, long>? whole = null) => (step, _) => inputs => {
        OnnxValue value = inputs[0]!;
        int[]? axes = Axes(step, inputs, 1, value.Rank);
        if (axes is null or [] && step.Whole("noop_with_empty_axes", 0) is 1) {
            return [value];
        }
        axes = axes is null or [] ? [.. Enumerable.Range(0, value.Rank)] : axes;
        int[] kept = [.. value.Shape.Select((size, dim) => axes.Contains(dim) ? 1 : size)];
        int[] shape = step.Whole("keepdims", 1) is 1 ? kept : [.. value.Shape.Where((_, dim) => !axes.Contains(dim))];
        if (value.IsExact && whole is not null && axes.Length == value.Rank) {
            return [new OnnxValue([whole(value.Numbers)], shape, value.Kind)];
        }
        return [new OnnxValue((axes.Length is 0 ? value.Tensor : function(value.Tensor, axes)).Reshape(shape), value.Kind)];
    };

    static OnnxOperation Best(OnnxStep step, Func<Tensor, int, bool, Tensor> function) => step.Whole("select_last_index", 0) is 1 ? throw new NotSupportedException("select_last_index")
        : inputs => [new OnnxValue(function(inputs[0]!.Tensor, Dim(step.Whole("axis", 0), inputs[0]!.Rank), step.Whole("keepdims", 1) is 1), OnnxKind.Whole)];

    // The longer ones

    public static int Dim(int dim, int rank) => dim < 0 ? dim + rank : dim;

    /// <summary>Lines up one number per channel with the channels of an input.</summary>
    static Tensor PerChannel(Tensor values, int rank) => values.Reshape([1, -1, .. Enumerable.Repeat(1, rank - 2)]);

    static Tensor Scale(Tensor value, float factor) => factor is 1 ? value : value * factor;

    /// <summary>Dimensions from a setting or, in newer files, from an input. Null if there are none.</summary>
    static int[]? Axes(OnnxStep step, OnnxValue?[] inputs, int input, int rank) => (inputs.Length > input && inputs[input] is OnnxValue given ? given.Sizes : step.Wholes("axes")) is int[] axes ? Array.ConvertAll(axes, axis => Dim(axis, rank)) : null;

    static OnnxOperation CastTo(OnnxKind kind, int type) => inputs => {
        OnnxValue value = inputs[0]!;
        return [
            value.Kind == kind ? value.As(type)
            : kind is OnnxKind.Truth ? value.IsExact ? new OnnxValue(Array.ConvertAll(value.Numbers, number => number is 0 ? 0L : 1L), value.Shape, kind) : new OnnxValue(1f - value.Tensor.Eq(0), kind)
            : kind is OnnxKind.Whole ? value.IsExact ? new OnnxValue(value.Numbers, value.Shape, kind) { Type = type } : new OnnxValue(value.Kind is OnnxKind.Truth ? value.Tensor : Whole(value.Tensor), kind) { Type = type }
            : new OnnxValue(value.Tensor)
        ];
    };

    /// <summary>Cuts off what is behind the point.</summary>
    static Tensor Whole(Tensor value) => value.Sign() * value.Abs().Floor();

    static OnnxOperation Clip(OnnxStep step) => inputs => {
        float low = inputs.Length > 1 && inputs[1] is OnnxValue least ? least.Single : step.Real("min", float.NegativeInfinity), high = inputs.Length > 2 && inputs[2] is OnnxValue most ? most.Single : step.Real("max", float.PositiveInfinity);
        return [inputs[0]!.IsExact ? new OnnxValue(Array.ConvertAll(inputs[0]!.Numbers, value => value < low ? (long) low : value > high ? (long) high : value), inputs[0]!.Shape, inputs[0]!.Kind) : new OnnxValue(inputs[0]!.Tensor.Clamp(low, high), inputs[0]!.Kind)];
    };

    static OnnxValue Divide(OnnxValue a, OnnxValue b) => a.IsExact && b.IsExact ? OnnxValue.Combine(a, b, (c, d) => c / d, a.Kind) : new OnnxValue(a.Kind is OnnxKind.Real ? a.Tensor / b.Tensor : Whole(a.Tensor / b.Tensor), a.Kind);

    /// <summary>The usual remainder has the sign of the second number, and the one of C the sign of the first.</summary>
    static OnnxOperation Remainder(bool isLikeC) => inputs => {
        (OnnxValue a, OnnxValue b) = (inputs[0]!, inputs[1]!);
        return [a.IsExact && b.IsExact ? OnnxValue.Combine(a, b, (c, d) => isLikeC ? c % d : (c % d + d) % d, a.Kind) : new OnnxValue(a.Tensor - (isLikeC ? Whole(a.Tensor / b.Tensor) : (a.Tensor / b.Tensor).Floor()) * b.Tensor, a.Kind)];
    };

    static OnnxValue Power(OnnxValue a, OnnxValue b) {
        if (a.IsExact && b.IsExact) {
            return OnnxValue.Combine(a, b, (c, d) => (long) Math.Pow(c, d), a.Kind);
        }
        if (OnnxValue.Count(b.Shape) is 1) {
            float exponent = b.Single;
            Tensor result = exponent is 2 ? a.Tensor.Square() : exponent is 0.5f ? a.Tensor.Sqrt() : exponent is 1 ? a.Tensor : a.Tensor.Pow(exponent);
            return new OnnxValue(result.Reshape(OnnxValue.Common(a.Shape, b.Shape)), a.Kind);
        }
        // With several exponents, only bases above 0 have a real result everywhere.
        return Array.TrueForAll(a.Tensor.ToArray(), value => value > 0) ? new OnnxValue((a.Tensor.Log() * b.Tensor).Exp(), a.Kind) : throw new NotSupportedException("several exponents with bases that are not above 0");
    }

    static OnnxValue Choose(OnnxValue condition, OnnxValue yes, OnnxValue no) {
        if (!condition.IsExact || !yes.IsExact || !no.IsExact) {
            return new OnnxValue(Tensor.Where(condition.Tensor, yes.Tensor, no.Tensor), yes.Kind);
        }
        int[] shape = OnnxValue.Common(OnnxValue.Common(condition.Shape, yes.Shape), no.Shape);
        (long[] keep, long[] a, long[] b) = (condition.Expand(shape).Numbers, yes.Expand(shape).Numbers, no.Expand(shape).Numbers);
        return new OnnxValue([.. keep.Select((own, i) => own is not 0 ? a[i] : b[i])], shape, yes.Kind);
    }

    static OnnxValue Reshape(OnnxValue value, int[] wanted, bool allowsZero) {
        int[] shape = [.. wanted.Select((size, dim) => size is 0 && !allowsZero ? value.Shape[dim] : size)];
        int open = Array.IndexOf(shape, -1);
        if (open >= 0) {
            int known = shape.Where(size => size is not -1).Aggregate(1, (a, b) => a * b);
            shape[open] = known is 0 ? 0 : OnnxValue.Count(value.Shape) / known;
        }
        return value.Reshape(shape);
    }

    static OnnxValue Turn(OnnxValue value, int[] order) {
        if (!value.IsExact) {
            return new OnnxValue(value.Tensor.Permute(order), value.Kind);
        }
        int[] shape = [.. order.Select(dim => value.Shape[dim])];
        long[] source = value.Numbers, result = new long[source.Length];
        for (int i = 0; i < result.Length; i++) {
            int rest = i, place = 0;
            for (int dim = shape.Length - 1; dim >= 0; dim--) {
                place += rest % shape[dim] * OnnxValue.Count(value.Shape[(order[dim] + 1)..]);
                rest /= shape[dim];
            }
            result[i] = source[place];
        }
        return new OnnxValue(result, shape, value.Kind);
    }

    /// <summary>Rounded weights of the file are the same each time, so a step that only arranges them runs once.</summary>
    static OnnxOperation Once(OnnxOperation run) {
        OnnxValue? stored = null;
        return inputs => {
            if (stored is not null) {
                return [stored];
            }
            OnnxValue[] results = run(inputs);
            if (inputs is [{ IsFixed: true, IsSmall: true }, ..] && inputs.All(input => input is null or { IsFixed: true })) {
                results[0].IsFixed = true;
                stored = results[0];
            }
            return results;
        };
    }

    public static OnnxValue Join(OnnxValue[] parts, int axis) {
        axis = Dim(axis, parts[0].Rank);
        int[] shape = [.. parts[0].Shape];
        shape[axis] = parts.Sum(part => part.Shape[axis]);
        OnnxValue[] filled = [.. parts.Where(part => part.Shape[axis] > 0)];                  // the first caches of a language model are empty
        if (filled.Length < 2) {
            return filled.Length is 1 ? filled[0] : parts[0];
        }
        if (!Array.TrueForAll(filled, part => part.IsExact)) {
            return new OnnxValue(Tensor.Cat(axis, Array.ConvertAll(filled, part => part.Tensor)), parts[0].Kind);
        }
        List<long> result = [];
        int inner = OnnxValue.Count(shape[(axis + 1)..]);
        for (int row = 0; row < OnnxValue.Count(shape[..axis]); row++) {
            foreach (OnnxValue part in filled) {
                int size = part.Shape[axis] * inner;
                result.AddRange(part.Numbers.AsSpan(row * size, size));
            }
        }
        return new OnnxValue([.. result], shape, parts[0].Kind);
    }

    static OnnxValue[] Split(OnnxStep step, OnnxValue?[] inputs) {
        int axis = Dim(step.Whole("axis", 0), inputs[0]!.Rank), size = inputs[0]!.Shape[axis], count = step.Whole("num_outputs", step.Outputs.Length), equal = (size + count - 1) / count;
        int[] sizes = inputs.Length > 1 && inputs[1] is OnnxValue given ? given.Sizes : step.Wholes("split") ?? [.. Enumerable.Range(0, count).Select(part => Math.Max(0, Math.Min(equal, size - part * equal)))];
        int start = 0;
        return Array.ConvertAll(sizes, own => inputs[0]!.Pick(axis, [.. Enumerable.Range((start += own) - own, own)]));
    }

    static OnnxValue Slice(OnnxStep step, OnnxValue?[] inputs) {
        OnnxValue value = inputs[0]!;
        int[]? Given(int input, string setting) => inputs.Length > input ? inputs[input]?.Sizes : step.Wholes(setting);
        int[] starts = Given(1, "starts")!, ends = Given(2, "ends")!, axes = Given(3, "axes") ?? [.. Enumerable.Range(0, starts.Length)], steps = Given(4, "steps") ?? [.. Enumerable.Repeat(1, starts.Length)];
        for (int i = 0; i < axes.Length; i++) {
            int axis = Dim(axes[i], value.Rank), size = value.Shape[axis], by = steps[i];
            // Going backwards, a place before the first one means "to the very start".
            int start = Math.Clamp(starts[i] < 0 ? starts[i] + size : starts[i], 0, by > 0 ? size : size - 1), end = ends[i] < 0 ? Math.Max(ends[i], -size - 1) + size : ends[i];
            end = Math.Clamp(end, by > 0 ? 0 : -1, size);
            int count = Math.Max(0, by > 0 ? (end - start + by - 1) / by : (start - end - by - 1) / -by);
            if (count != size || by is not 1) {
                value = value.Pick(axis, [.. Enumerable.Range(0, count).Select(place => start + place * by)]);
            }
        }
        return value;
    }

    static OnnxOperation Pad(OnnxStep step) {
        PadMode mode = step.Text("mode", "constant") switch { "constant" => PadMode.Constant, "reflect" => PadMode.Reflect, "edge" => PadMode.Replicate, string other => throw new NotSupportedException($"the mode {other}") };
        return inputs => {
            int[] sizes = inputs.Length > 1 ? inputs[1]!.Sizes : step.Wholes("pads") ?? step.Wholes("paddings")!, axes = Axes(step, inputs, 3, inputs[0]!.Rank) ?? [.. Enumerable.Range(0, inputs[0]!.Rank)];
            float fill = inputs.Length > 2 && inputs[2] is OnnxValue own ? own.Single : step.Real("value", 0);
            Tensor value = inputs[0]!.Tensor;
            foreach ((int i, int axis) in axes.Index()) {
                int before = sizes[i], after = sizes[i + axes.Length];
                value = before < 0 || after < 0 ? value.Slice(axis, Math.Max(0, -before), value.Size(axis) - Math.Max(0, -after)) : value;
                value = before > 0 || after > 0 ? value.Pad(axis, Math.Max(0, before), Math.Max(0, after), mode, fill) : value;
            }
            return [new OnnxValue(value, inputs[0]!.Kind)];
        };
    }

    static OnnxOperation DepthToSpace(int size, bool isColumnsFirst) => inputs => {
        int[] s = inputs[0]!.Shape;
        int channels = s[1] / (size * size);
        Tensor value = isColumnsFirst ? inputs[0]!.Tensor.Reshape(s[0], channels, size, size, s[2], s[3]).Permute(0, 1, 4, 2, 5, 3) : inputs[0]!.Tensor.Reshape(s[0], size, size, channels, s[2], s[3]).Permute(0, 3, 4, 1, 5, 2);
        return [new OnnxValue(value.Reshape(s[0], channels, s[2] * size, s[3] * size))];
    };

    static OnnxValue Range(OnnxValue start, OnnxValue end, OnnxValue step) {
        if (start.IsExact && end.IsExact && step.IsExact) {
            long first = start.Numbers[0], by = step.Numbers[0], count = Math.Max(0, (long) Math.Ceiling((end.Numbers[0] - first) / (double) by));
            return new OnnxValue([.. Enumerable.Range(0, (int) count).Select(place => first + place * by)], [(int) count]);
        }
        int length = Math.Max(0, (int) MathF.Ceiling((end.Single - start.Single) / step.Single));
        return new OnnxValue(Tensor.Arange(length) * step.Single + start.Single, start.Kind);
    }

    /// <summary>Places counted from the end become usual ones.</summary>
    static Tensor Positive(OnnxValue index, int size)
        => index.IsExact ? Tensor.FromArray(Array.ConvertAll(index.Numbers, place => (float) (place < 0 ? place + size : place)), index.Shape) : Tensor.Where(index.Tensor.Lt(0), index.Tensor + size, index.Tensor);

    static OnnxValue Gather(OnnxValue value, OnnxValue index, int axis) {
        axis = Dim(axis, value.Rank);
        int[] shape = [.. value.Shape[..axis], .. index.Shape, .. value.Shape[(axis + 1)..]];
        return index.IsExact || value.IsSmall ? value.Pick(axis, index.Sizes, index).Reshape(shape) : new OnnxValue(value.Tensor.IndexSelect(axis, Positive(index, value.Shape[axis]).Reshape(-1)).Reshape(shape), value.Kind);
    }

    /// <summary>Turns places with several coordinates into row numbers of the flat value.</summary>
    static (Tensor Index, int[] Lead, int[] Inner) Rows(int[] shape, OnnxValue index) {
        int depth = index.Shape[^1];
        int[] places = index.Sizes;
        float[] rows = new float[depth is 0 ? 1 : places.Length / depth];
        for (int row = 0; row < rows.Length; row++) {
            int place = 0;
            for (int dim = 0; dim < depth; dim++) {
                place = place * shape[dim] + Dim(places[row * depth + dim], shape[dim]);
            }
            rows[row] = place;
        }
        return (Tensor.FromArray(rows, rows.Length), index.Shape[..^1], shape[depth..]);
    }

    /// <summary>Puts new values at some places and keeps the others.</summary>
    static Tensor Replace(Tensor value, int axis, Tensor index, Tensor updates)
        => value * Tensor.Zeros(value.Shape).ScatterAdd(axis, index, Tensor.Ones(index.Shape)).Eq(0) + Tensor.Zeros(value.Shape).ScatterAdd(axis, index, updates);

    /// <summary>As in NumPy, a vector on the left is a row and one on the right is a column, and that dimension vanishes again.</summary>
    public static Tensor Multiply(Tensor a, Tensor b) {
        Tensor result = (a.Rank is 1 ? a.Unsqueeze(0) : a).MatMul(b.Rank is 1 ? b.Unsqueeze(1) : b);
        result = b.Rank is 1 ? result.Squeeze(-1) : result;
        return a.Rank is 1 ? result.Squeeze(b.Rank is 1 ? -1 : -2) : result;
    }

    /// <summary>Until version 13, everything from the axis on counted as one long list.</summary>
    static OnnxOperation OverAxis(OnnxStep step, int version, Func<Tensor, int, Tensor> function) => inputs => {
        Tensor value = inputs[0]!.Tensor;
        int axis = Dim(step.Whole("axis", version < 13 ? 1 : -1), value.Rank);
        return [new OnnxValue(version < 13 && axis < value.Rank - 1 ? function(value.Reshape(OnnxValue.Count(value.Shape[..axis]), -1), 1).Reshape(value.Shape) : function(value, axis))];
    };

    /// <summary>Swaps dimensions. Rounded weights of the file are the same each time, so they are turned only once.</summary>
    static OnnxOperation Transpose(OnnxStep step) => Once(inputs => [Turn(inputs[0]!, step.Wholes("perm") ?? [.. Enumerable.Range(0, inputs[0]!.Rank).Reverse()])]);

    /// <summary>One number for each side, usually 1.</summary>
    public static int[] PerSide(OnnxStep step, string setting, int count) => step.Wholes(setting) ?? [.. Enumerable.Repeat(1, count)];

    /// <summary>What to add before and after each side.</summary>
    public static (int Before, int After)[] Sides(OnnxStep step, int[] sizes, int[] kernel, int[] strides, int[] dilations, bool roundsUp = false) {
        string auto = step.Text("auto_pad", "NOTSET");
        int[] pads = step.Wholes("pads") ?? new int[2 * sizes.Length];
        return [.. sizes.Select((size, side) => {
            int stride = strides[side], window = dilations[side] * (kernel[side] - 1) + 1;
            if (auto is "SAME_UPPER" or "SAME_LOWER") {
                int all = Math.Max(0, ((size + stride - 1) / stride - 1) * stride + window - size), less = all / 2;
                return auto is "SAME_UPPER" ? (less, all - less) : (all - less, less);
            }
            (int before, int after) = auto is "VALID" ? (0, 0) : (pads[side], pads[side + sizes.Length]);
            if (roundsUp) {
                int steps = (size + before + after - window + stride - 1) / stride;
                steps -= steps * stride >= size + before ? 1 : 0;                                  // a window must not start behind the image
                after = Math.Max(after, steps * stride + window - size - before);
            }
            return (before, after);
        })];
    }

    static Tensor PadSides(Tensor value, (int Before, int After)[] sides, float fill = 0) => sides.Index().Aggregate(value, (own, side) => side.Item is (0, 0) ? own : own.Pad(side.Index + 2, side.Item.Before, side.Item.After, PadMode.Constant, fill));

    static OnnxOperation Convolve(OnnxStep step) {
        int groups = step.Whole("group", 1);
        return inputs => {
            (Tensor value, Tensor filters) = (inputs[0]!.Tensor, inputs[1]!.Tensor);
            int[] stride = PerSide(step, "strides", value.Rank - 2), dilation = PerSide(step, "dilations", value.Rank - 2);
            (int Before, int After)[] sides = Sides(step, value.Shape[2..], filters.Shape[2..], stride, dilation);
            bool isAlike = sides.All(side => side.Before == side.After);
            Tensor result = Convolution.Conv(isAlike ? value : PadSides(value, sides), filters, null, stride, isAlike ? [.. sides.Select(side => side.Before)] : new int[sides.Length], dilation, groups);
            return [new OnnxValue(AddShift(result, inputs))];
        };
    }

    static Tensor AddShift(Tensor result, OnnxValue?[] inputs) => inputs.Length > 2 && inputs[2] is OnnxValue shift ? result + PerChannel(shift.Tensor, result.Rank) : result;

    static OnnxOperation ConvolveTransposed(OnnxStep step) {
        int groups = step.Whole("group", 1);
        if (step.Has("output_shape") || step.Text("auto_pad", "NOTSET") is not ("NOTSET" or "VALID")) {
            throw new NotSupportedException("output_shape or auto_pad");
        }
        return inputs => {
            int count = inputs[0]!.Rank - 2;
            Tensor result = Convolution.ConvTranspose(inputs[0]!.Tensor, inputs[1]!.Tensor, null, PerSide(step, "strides", count), new int[count], PerSide(step, "dilations", count), groups);
            int[] pads = step.Wholes("pads") ?? new int[2 * count], more = step.Wholes("output_padding") ?? new int[count];
            for (int side = 0; side < count; side++) {
                int end = result.Size(side + 2) - pads[side + count] + more[side];
                result = end > result.Size(side + 2) ? result.Pad(side + 2, 0, end - result.Size(side + 2)) : result;
                result = result.Slice(side + 2, pads[side], end);
            }
            return [new OnnxValue(AddShift(result, inputs))];
        };
    }

    static OnnxOperation MaxPool(OnnxStep step) {
        int[] size = step.Wholes("kernel_shape")!, stride = PerSide(step, "strides", size.Length), dilation = PerSide(step, "dilations", size.Length);
        if (step.Uses(1)) {
            throw new NotSupportedException("the places of the largest values");
        }
        return inputs => {
            Tensor value = inputs[0]!.Tensor;
            (int, int)[] sides = Sides(step, value.Shape[2..], size, stride, dilation, step.Whole("ceil_mode", 0) is 1);
            return [new OnnxValue(Convolution.MaxPool(PadSides(value, sides, float.NegativeInfinity), size, stride, new int[size.Length], dilation))];
        };
    }

    public static OnnxOperation AveragePool(OnnxStep step) {
        int[] kernel = step.Wholes("kernel_shape")!, stride = PerSide(step, "strides", kernel.Length), dilation = PerSide(step, "dilations", kernel.Length), none = new int[kernel.Length];
        return inputs => {
            Tensor value = inputs[0]!.Tensor;
            int channels = value.Size(1);
            (int, int)[] own = Sides(step, value.Shape[2..], kernel, stride, dilation), sides = Sides(step, value.Shape[2..], kernel, stride, dilation, step.Whole("ceil_mode", 0) is 1);
            Tensor sum = Convolution.Conv(PadSides(value, sides), Tensor.Ones([channels, 1, .. kernel]), null, stride, none, dilation, channels);
            // Usually only real values count. With count_include_pad, the wanted border counts too, but never what was added for rounding up.
            Tensor counts = Tensor.Ones([1, 1, .. value.Shape[2..]]);
            bool countsBorder = step.Whole("count_include_pad", 0) is 1;
            counts = countsBorder ? PadSides(PadSides(counts, own, 1), [.. sides.Zip(own, (all, part) => (all.Item1 - part.Item1, all.Item2 - part.Item2))]) : PadSides(counts, sides);
            return [new OnnxValue(sum / Convolution.Conv(counts, Tensor.Ones([1, 1, .. kernel]), null, stride, none, dilation))];
        };
    }

    /// <summary>Each new pixel is a mix of the two nearest old ones, one dimension after the other.</summary>
    static OnnxOperation Resize(OnnxStep step, int version) {
        string mode = step.Text("mode", "nearest"), from = step.Text("coordinate_transformation_mode", version < 11 ? "asymmetric" : "half_pixel"), rounding = step.Text("nearest_mode", version < 11 ? "floor" : "round_prefer_floor");
        if (mode is not ("nearest" or "linear" or "bilinear") || from is not ("half_pixel" or "pytorch_half_pixel" or "asymmetric" or "align_corners") || step.Whole("antialias", 0) is 1 || step.Text("keep_aspect_ratio_policy", "stretch") is not "stretch") {
            throw new NotSupportedException($"the way to resize ({mode}, {from})");
        }
        return inputs => {
            OnnxValue? scales = version < 11 ? inputs.ElementAtOrDefault(1) : inputs.ElementAtOrDefault(2), sizes = inputs.ElementAtOrDefault(3);
            Tensor value = inputs[0]!.Tensor;
            int[] axes = Axes(step, [], 0, value.Rank) ?? [.. Enumerable.Range(0, value.Rank)];
            float[]? factors = scales is { Shape: not [0] } ? scales.Tensor.ToArray() : step.Settings.GetValueOrDefault("scales") as float[];
            foreach ((int i, int axis) in axes.Index()) {
                int old = value.Size(axis), size = sizes is null ? (int) MathF.Floor(old * factors![i]) : sizes.Sizes[i];
                float factor = sizes is null ? factors![i] : (float) size / old;
                if (size != old || factor is not 1) {
                    value = Along(value, axis, old, size, factor);
                }
            }
            return [new OnnxValue(value)];
        };

        Tensor Along(Tensor value, int axis, int old, int size, float factor) {
            float[] low = new float[size], high = new float[size], share = new float[size];
            for (int i = 0; i < size; i++) {
                float place = from switch {
                    "asymmetric" => i / factor, "align_corners" => size is 1 ? 0 : i * (old - 1f) / (size - 1), "pytorch_half_pixel" when size is 1 => 0, _ => (i + 0.5f) / factor - 0.5f          // floats as in ONNX Runtime, so that places halfway between two pixels go the same way
                };
                if (mode is "nearest") {
                    float near = rounding switch { "floor" => MathF.Floor(place), "ceil" => MathF.Ceiling(place), "round_prefer_ceil" => MathF.Floor(place + 0.5f), _ => MathF.Ceiling(place - 0.5f) };
                    low[i] = Math.Clamp(near, 0, old - 1);
                    continue;
                }
                place = Math.Clamp(place, 0, old - 1);
                low[i] = MathF.Floor(place);
                high[i] = Math.Min(low[i] + 1, old - 1);
                share[i] = place - low[i];
            }
            Tensor first = value.IndexSelect(axis, Tensor.FromArray(low, size));
            if (mode is "nearest") {
                return first;
            }
            Tensor shares = Tensor.FromArray(share, [size, .. Enumerable.Repeat(1, value.Rank - axis - 1)]);
            return first * (1f - shares) + value.IndexSelect(axis, Tensor.FromArray(high, size)) * shares;
        }
    }
}
