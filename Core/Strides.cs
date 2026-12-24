namespace Grove.Core;

/// <summary>Where an element sits in flat storage: the base offset plus each index times its stride.</summary>
public static class Strides {
    /// <summary>Strides of a tensor stored row by row with no gaps.</summary>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The step between neighbouring elements along each dimension.</returns>
    public static int[] Contiguous(int[] shape) {
        int[] strides = new int[shape.Length];
        int elementsAfter = 1;
        for (int dim = shape.Length - 1; dim >= 0; dim--) { strides[dim] = elementsAfter; elementsAfter *= shape[dim]; }
        return strides;
    }

    /// <summary>Position of one element in flat storage.</summary>
    /// <param name="baseOffset">Where the tensor starts in storage.</param>
    /// <param name="index">Index along each dimension.</param>
    /// <param name="strides">Elements to skip per step along each dimension.</param>
    /// <returns>The position of the element in flat storage.</returns>
    public static long Offset(long baseOffset, int[] index, int[] strides) {
        long offset = baseOffset;
        for (int dim = 0; dim < index.Length; dim++) {
            offset += (long) index[dim] * strides[dim];
        }
        return offset;
    }
}
