namespace Grove.Core;

/// <summary>Sums of products written with index letters, such as "bij,bjk->bik".</summary>
/// <remarks>Use it when a product over several dimensions would need many calls of <c>Permute</c>, <c>Reshape</c> and <c>MatMul</c>. For a plain matrix product, <c>MatMul</c> is easier to read.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Einsum" /></example>
public static class Einsum {
    /// <summary>Evaluates a pattern. Letters missing from the output are summed over.</summary>
    /// <param name="pattern">Letters of each input separated by commas, then "->" and the letters of the output.</param>
    /// <param name="inputs">One tensor per letter group.</param>
    /// <returns>The result, with its dimensions in the order of the output letters.</returns>
    public static Tensor Apply(string pattern, params Tensor[] inputs) {
        string[] sides = pattern.Replace(" ", "").Split("->");
        string[] groups = sides[0].Split(',');
        if (sides.Length is not 2 || groups.Length != inputs.Length) {
            throw new ArgumentException($"'{pattern}' does not describe {inputs.Length} inputs and an output.", nameof(pattern));
        }
        for (int i = 0; i < groups.Length; i++) {
            if (groups[i].Length != inputs[i].Rank || groups[i].Distinct().Count() != groups[i].Length) {
                throw new ArgumentException($"'{groups[i]}' needs one different letter per dimension of input {i}.", nameof(pattern));
            }
        }
        string wanted = sides[1];
        if (wanted.Distinct().Count() != wanted.Length || wanted.Any(letter => !sides[0].Contains(letter))) {
            throw new ArgumentException($"The output '{wanted}' repeats a letter or uses an unknown one.", nameof(pattern));
        }
        Tensor result = inputs[0];
        string letters = groups[0];
        for (int i = 1; i < inputs.Length; i++) {
            string stillNeeded = wanted + string.Concat(groups[(i + 1)..]);
            (result, letters) = Contract(result, letters, inputs[i], groups[i], stillNeeded);
        }
        (result, letters) = SumOut(result, letters, wanted);
        return result.Permute([.. wanted.Select(letter => letters.IndexOf(letter))]);
    }

    /// <summary>Multiplies two tensors with one matrix multiply, summing over letters that are not needed any more.</summary>
    static (Tensor Result, string Letters) Contract(Tensor left, string leftLetters, Tensor right, string rightLetters, string needed) {
        (left, leftLetters) = SumOut(left, leftLetters, needed + rightLetters);
        (right, rightLetters) = SumOut(right, rightLetters, needed + leftLetters);
        string shared = string.Concat(leftLetters.Where(rightLetters.Contains));
        string batch = string.Concat(shared.Where(needed.Contains)), summed = string.Concat(shared.Where(letter => !needed.Contains(letter)));
        string leftOnly = string.Concat(leftLetters.Where(letter => !shared.Contains(letter)));
        string rightOnly = string.Concat(rightLetters.Where(letter => !shared.Contains(letter)));

        int[] Sizes(Tensor tensor, string letters, string chosen) => [.. chosen.Select(letter => tensor.Size(letters.IndexOf(letter)))];
        int[] batchSizes = Sizes(left, leftLetters, batch), summedSizes = Sizes(left, leftLetters, summed);
        int[] leftSizes = Sizes(left, leftLetters, leftOnly), rightSizes = Sizes(right, rightLetters, rightOnly);
        if (!Sizes(right, rightLetters, shared).SequenceEqual(Sizes(left, leftLetters, shared))) {
            throw new ArgumentException($"Dimensions named '{shared}' have different sizes.");
        }
        Tensor leftMatrix = left.Permute([.. (batch + leftOnly + summed).Select(letter => leftLetters.IndexOf(letter))])
                                .Reshape([.. batchSizes, Kernels.Count(leftSizes), Kernels.Count(summedSizes)]);
        Tensor rightMatrix = right.Permute([.. (batch + summed + rightOnly).Select(letter => rightLetters.IndexOf(letter))])
                                  .Reshape([.. batchSizes, Kernels.Count(summedSizes), Kernels.Count(rightSizes)]);
        return (leftMatrix.MatMul(rightMatrix).Reshape([.. batchSizes, .. leftSizes, .. rightSizes]), batch + leftOnly + rightOnly);
    }

    static (Tensor Result, string Letters) SumOut(Tensor tensor, string letters, string needed) {
        int[] dims = [.. Enumerable.Range(0, letters.Length).Where(dim => !needed.Contains(letters[dim]))];
        return dims.Length is 0 ? (tensor, letters) : (tensor.Sum(dims), string.Concat(letters.Where(needed.Contains)));
    }
}
