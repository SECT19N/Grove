namespace Grove.Core;

// Signatures only. The engine behind them is not written yet.
public sealed class Tensor {
    public int[] Shape => throw new NotImplementedException();
    public int Rank => throw new NotImplementedException();
    public int Size(int dim) => throw new NotImplementedException();

    // Creation
    public static Tensor Zeros(params int[] shape) => throw new NotImplementedException();
    public static Tensor Ones(params int[] shape) => throw new NotImplementedException();
    public static Tensor Full(float value, params int[] shape) => throw new NotImplementedException();
    public static Tensor Rand(params int[] shape) => throw new NotImplementedException();
    public static Tensor Randn(params int[] shape) => throw new NotImplementedException();
    public static Tensor Arange(int n) => throw new NotImplementedException();
    public static Tensor Eye(int n) => throw new NotImplementedException();
    public static Tensor FromArray(float[] data, params int[] shape) => throw new NotImplementedException();
    public float[] ToArray() => throw new NotImplementedException();
    public float Item() => throw new NotImplementedException();

    // Element-wise operations
    public static Tensor operator +(Tensor a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator +(Tensor a, float b) => throw new NotImplementedException();
    public static Tensor operator +(float a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator -(Tensor a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator -(Tensor a, float b) => throw new NotImplementedException();
    public static Tensor operator -(float a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator *(Tensor a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator *(Tensor a, float b) => throw new NotImplementedException();
    public static Tensor operator *(float a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator /(Tensor a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator /(Tensor a, float b) => throw new NotImplementedException();
    public static Tensor operator /(float a, Tensor b) => throw new NotImplementedException();
    public static Tensor operator -(Tensor a) => throw new NotImplementedException();
    public Tensor Exp() => throw new NotImplementedException();
    public Tensor Log() => throw new NotImplementedException();
    public Tensor Sqrt() => throw new NotImplementedException();
    public Tensor Abs() => throw new NotImplementedException();
    public Tensor Pow(float p) => throw new NotImplementedException();
    public Tensor Square() => throw new NotImplementedException();
    public Tensor Sign() => throw new NotImplementedException();
    public Tensor Sin() => throw new NotImplementedException();
    public Tensor Cos() => throw new NotImplementedException();
    public Tensor Tanh() => throw new NotImplementedException();
    public Tensor Sigmoid() => throw new NotImplementedException();
    public Tensor Erf() => throw new NotImplementedException();
    public Tensor Clamp(float min, float max) => throw new NotImplementedException();
    public Tensor Maximum(Tensor other) => throw new NotImplementedException();
    public Tensor Minimum(Tensor other) => throw new NotImplementedException();
    public Tensor Gt(Tensor other) => throw new NotImplementedException();
    public Tensor Gt(float other) => throw new NotImplementedException();
    public Tensor Ge(Tensor other) => throw new NotImplementedException();
    public Tensor Ge(float other) => throw new NotImplementedException();
    public Tensor Lt(Tensor other) => throw new NotImplementedException();
    public Tensor Lt(float other) => throw new NotImplementedException();
    public Tensor Le(Tensor other) => throw new NotImplementedException();
    public Tensor Le(float other) => throw new NotImplementedException();
    public Tensor Eq(Tensor other) => throw new NotImplementedException();
    public Tensor Eq(float other) => throw new NotImplementedException();
    public static Tensor Where(Tensor cond, Tensor a, Tensor b) => throw new NotImplementedException();

    // Reductions
    public Tensor Sum(int dim, bool keepDim = false) => throw new NotImplementedException();
    public Tensor Sum() => throw new NotImplementedException();
    public Tensor Mean(int dim, bool keepDim = false) => throw new NotImplementedException();
    public Tensor Mean() => throw new NotImplementedException();
    public Tensor Max(int dim, bool keepDim = false) => throw new NotImplementedException();
    public Tensor Max() => throw new NotImplementedException();
    public Tensor Min(int dim, bool keepDim = false) => throw new NotImplementedException();
    public Tensor Min() => throw new NotImplementedException();
    public Tensor Argmax(int dim, bool keepDim = false) => throw new NotImplementedException();
    public (Tensor Values, Tensor Indices) TopK(int k, int dim = -1) => throw new NotImplementedException();
    public (Tensor Values, Tensor Indices) Sort(int dim = -1, bool descending = false) => throw new NotImplementedException();

    // Shape and indexing
    public Tensor Reshape(params int[] shape) => throw new NotImplementedException();
    public Tensor Transpose(int d0, int d1) => throw new NotImplementedException();
    public Tensor T => throw new NotImplementedException();
    public Tensor Permute(params int[] dims) => throw new NotImplementedException();
    public Tensor Unsqueeze(int dim) => throw new NotImplementedException();
    public Tensor Squeeze(int dim) => throw new NotImplementedException();
    public Tensor Slice(int dim, int start, int end) => throw new NotImplementedException();
    public Tensor Gather(int dim, Tensor index) => throw new NotImplementedException();
    public Tensor IndexSelect(int dim, Tensor index) => throw new NotImplementedException();
    public Tensor RepeatInterleave(int repeats, int dim) => throw new NotImplementedException();
    public static Tensor Cat(int dim, params Tensor[] ts) => throw new NotImplementedException();

    // Linear algebra and autograd
    public Tensor MatMul(Tensor other) => throw new NotImplementedException();
    public Tensor Detach() => throw new NotImplementedException();
}
