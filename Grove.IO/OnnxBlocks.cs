using Grove.Core;

namespace Grove.IO;

/// <summary>Weights of ONNX Runtime with few bits. Each row is cut into blocks with a scale of their own.</summary>
static class OnnxBlocks {
    /// <summary>The block of <see cref="NumberType.Int4"/>.</summary>
    const int OwnBlock = 32;

    /// <summary>The number that stands for zero in <see cref="NumberType.Int4"/>.</summary>
    const int OwnZero = 8;

    /// <summary>Weights that are ready for multiplying.</summary>
    /// <param name="Packed">The weights in 4 bits, as if 8 stood for zero.</param>
    /// <param name="Shifts">What that changes for each block, shaped [blocks, outputs], or null if nothing.</param>
    /// <param name="Plain">The weights as floats, shaped [inputs, outputs], if they do not fit 4 bits.</param>
    sealed record Ready(PackedWeights? Packed, Tensor? Shifts, Tensor? Plain);

    /// <summary>MatMulNBits: a matrix product with such weights.</summary>
    public static OnnxOperation Multiply(OnnxStep step) {
        int inputs = step.Whole("K", 0), outputs = step.Whole("N", 0), block = step.Whole("block_size", 0), bits = step.Whole("bits", 4);
        if (step.Whole("weight_prepacked", 0) is not 0) {
            throw new NotSupportedException("weights that are arranged for NVIDIA cards (weight_prepacked)");
        }
        if (step.Text("activation", "") is { Length: > 0 } activation) {
            throw new NotSupportedException($"the activation {activation}");
        }
        CheckBlock(block, bits);
        // Only level 4 allows to round the inputs to 8 bits too, which is faster. Otherwise it changes the scores of a language model visibly.
        bool isExact = step.Whole("accuracy_level", 0) is not 4;
        int blocks = (inputs + block - 1) / block;
        Ready? stored = null;
        return given => {
            Ready own = stored ?? Prepare(given[1]!, given[2]!, given.ElementAtOrDefault(3));
            if (given[1]!.IsFixed && given[2]!.IsFixed && given.ElementAtOrDefault(3) is null or { IsFixed: true }) {
                stored = own;
            }
            Tensor value = given[0]!.Tensor;
            Tensor product = own.Packed is null ? OnnxOperations.Multiply(value, own.Plain!) : Tensor.MultiplyPacked(value, own.Packed);
            if (own.Shifts is not null) {
                int missing = blocks * block - inputs;
                Tensor filled = missing is 0 ? value : value.Pad(value.Rank - 1, 0, missing);
                product += OnnxOperations.Multiply(filled.Reshape([.. value.Shape[..^1], blocks, block]).Sum(-1), own.Shifts);
            }
            return [new OnnxValue(given.ElementAtOrDefault(5) is OnnxValue shift ? product + shift.Tensor : product)];
        };

        Ready Prepare(OnnxValue weights, OnnxValue scale, OnnxValue? zero) {
            weights = weights.ToSmall();
            int rowBytes = blocks * (block * bits / 8);
            if (OnnxValue.Count(weights.Shape) != outputs * rowBytes || OnnxValue.Count(scale.Shape) != outputs * blocks) {
                throw new ArgumentException($"{outputs} outputs with {blocks} blocks of {block} do not fit weights shaped [{string.Join(", ", weights.Shape)}] and scales shaped [{string.Join(", ", scale.Shape)}].");
            }
            float[] scales = scale.Tensor.ToArray(), zeros = Zeros(zero, outputs, blocks, bits);
            if (bits is not 4 || block % OwnBlock is not 0 || !weights.IsFixed) {
                // As [inputs, outputs], the order in which products are fastest.
                byte[] codes = weights.Codes;
                float[] plain = new float[checked(inputs * outputs)];
                Kernels.Split(outputs, plain.Length, (start, end) => {
                    for (int output = start; output < end; output++) {
                        for (int input = 0; input < inputs; input++) {
                            int part = output * blocks + input / block;
                            plain[input * outputs + output] = (Code(codes.AsSpan(output * rowBytes), input, bits) - zeros[part]) * scales[part];
                        }
                    }
                });
                return new Ready(null, null, Tensor.FromArray(plain, inputs, outputs));
            }
            PackedWeights packed = weights.AsBlocks(scale, isExact, codes => Pack(codes, scales, outputs, inputs, block, isExact));
            if (Array.TrueForAll(zeros, own => own is OwnZero)) {
                return new Ready(packed, null, null);
            }
            // (code - zero) * scale = (code - 8) * scale + (8 - zero) * scale, and the last part is the same for a whole block.
            float[] shifts = new float[blocks * outputs];
            for (int i = 0; i < scales.Length; i++) {
                shifts[i % blocks * outputs + i / blocks] = (OwnZero - zeros[i]) * scales[i];
            }
            return new Ready(packed, Tensor.FromArray(shifts, blocks, outputs), null);
        }
    }

    /// <summary>GatherBlockQuantized: takes rows of such weights, such as the vectors of tokens, and unpacks only these.</summary>
    public static OnnxOperation Gather(OnnxStep step) {
        int block = step.Whole("block_size", 128), bits = step.Whole("bits", 4);
        CheckBlock(block, bits);
        return given => {
            (OnnxValue data, OnnxValue index, OnnxValue scale) = (given[0]!, given[1]!, given[2]!);
            int rank = data.Rank;
            if (rank is not 2 || OnnxOperations.Dim(step.Whole("gather_axis", 0), rank) is not 0 || OnnxOperations.Dim(step.Whole("quantize_axis", 1), rank) is not 1) {
                throw new NotSupportedException("anything but rows of a matrix with blocks along each row.");
            }
            // Numbers with 4 bits are apart already. Bytes can hold several numbers.
            int perByte = data.Bits is 4 ? 1 : 8 / bits, rows = data.Shape[0], rowBytes = data.Shape[1], length = rowBytes * perByte, blocks = (length + block - 1) / block;
            if (OnnxValue.Count(scale.Shape) != rows * blocks) {
                throw new ArgumentException($"Blocks of {block} in [{rows}, {length}] need {rows * blocks} scales, not {OnnxValue.Count(scale.Shape)}.");
            }
            byte[] codes = data.ToSmall().Codes;
            bool isSigned = data.Type is OnnxReader.SignedByte;
            float[] scales = scale.Tensor.ToArray(), zeros = given.ElementAtOrDefault(3) is null && data.Bits is 4 ? new float[rows * blocks] : Zeros(given.ElementAtOrDefault(3), rows, blocks, bits);
            long[] chosen = index.Numbers;
            float[] result = new float[checked(chosen.Length * length)];
            Kernels.Split(chosen.Length, result.Length, (start, end) => {
                for (int i = start; i < end; i++) {
                    long row = chosen[i] < 0 ? chosen[i] + rows : chosen[i];
                    if (row < 0 || row >= rows) {
                        throw new ArgumentException($"There is no entry {chosen[i]} among {rows}.");
                    }
                    ReadOnlySpan<byte> own = codes.AsSpan((int) row * rowBytes, rowBytes);
                    for (int column = 0; column < length; column++) {
                        int part = (int) row * blocks + column / block;
                        int code = perByte > 1 ? Code(own, column, bits) : isSigned ? (sbyte) own[column] : own[column];
                        result[i * length + column] = (code - zeros[part]) * scales[part];
                    }
                }
            });
            return [new OnnxValue(Tensor.WithoutGradient(Tensor.FromArray(result, [.. index.Shape, length]), "GatherBlockQuantized", index.IsExact ? [] : [index.Tensor]))];
        };
    }

    /// <summary>Brings packed weights back to the order of the file.</summary>
    public static byte[] Unpack(PackedWeights weights, int[] shape) {
        byte[] rows = weights.ToBytes(), codes = new byte[OnnxValue.Count(shape)];
        int outputs = weights.Shape[0], length = rows.Length / outputs, wanted = codes.Length / outputs;
        for (int row = 0; row < outputs; row++) {
            rows.AsSpan(row * length, length).CopyTo(codes.AsSpan(row * wanted));
        }
        return codes;
    }

    /// <summary>The order is the same as in Grove, except that each row of the file is filled up to a whole block. Longer blocks repeat their scale.</summary>
    static PackedWeights Pack(byte[] codes, float[] scales, int outputs, int inputs, int block, bool isExact) {
        int length = (inputs + 1) / 2, rowBytes = codes.Length / outputs, blocks = scales.Length / outputs, ownBlocks = (inputs + OwnBlock - 1) / OwnBlock;
        byte[] rows = new byte[outputs * length];
        float[] ownScales = new float[outputs * ownBlocks];
        for (int row = 0; row < outputs; row++) {
            codes.AsSpan(row * rowBytes, length).CopyTo(rows.AsSpan(row * length));
            for (int i = 0; i < ownBlocks; i++) {
                ownScales[row * ownBlocks + i] = scales[row * blocks + i * OwnBlock / block];
            }
        }
        return isExact ? PackedWeights.Exact([outputs, inputs], rows, ownScales) : PackedWeights.FromBytes(NumberType.Int4, [outputs, inputs], false, rows, ownScales);
    }

    /// <summary>The number that stands for zero in each block: the middle, floats, or numbers packed like the weights.</summary>
    static float[] Zeros(OnnxValue? zero, int rows, int blocks, int bits) {
        float[] zeros = new float[rows * blocks];
        if (zero is null) {
            Array.Fill(zeros, 1 << bits - 1);
            return zeros;
        }
        if (zero.Kind is OnnxKind.Real || zero.Bits is 4) {
            float[] all = zero.Tensor.ToArray();
            return all.Length == zeros.Length ? all : throw new ArgumentException("There are not as many zeros as scales.");
        }
        byte[] codes = zero.ToSmall().Codes;
        int rowBytes = (blocks * bits + 7) / 8;
        if (codes.Length != rows * rowBytes) {
            throw new ArgumentException("There are not as many zeros as scales.");
        }
        for (int i = 0; i < zeros.Length; i++) {
            zeros[i] = Code(codes.AsSpan(i / blocks * rowBytes), i % blocks, bits);
        }
        return zeros;
    }

    /// <summary>Takes a number out of a row. The first ones are in the lowest bits.</summary>
    static int Code(ReadOnlySpan<byte> row, int place, int bits) => row[place * bits / 8] >> place * bits % 8 & (1 << bits) - 1;

    static void CheckBlock(int block, int bits) {
        if (bits is not (2 or 4 or 8)) {
            throw new NotSupportedException($"{bits} bits");
        }
        if (block < 16 || !int.IsPow2(block)) {
            throw new NotSupportedException($"blocks of {block}");
        }
    }
}
