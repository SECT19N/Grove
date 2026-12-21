namespace Grove.Core;

/// <summary>Where an element sits in flat storage: the base offset plus each index times its stride.</summary>
public static class Strides {
    public static int[] Contiguous(int[] shape) {
        var strides = new int[shape.Length];
        int elementsAfter = 1;
        for (int dim = shape.Length - 1; dim >= 0; dim--) { strides[dim] = elementsAfter; elementsAfter *= shape[dim]; }
        return strides;
    }

    public static long Offset(long baseOffset, int[] index, int[] strides) {
        long offset = baseOffset;
        for (int dim = 0; dim < index.Length; dim++) offset += (long) index[dim] * strides[dim];
        return offset;
    }
}
