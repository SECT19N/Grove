using System.Diagnostics;
using Grove.Core;
using Grove.Data;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

// Run with: dotnet run -c Release --project Grove.Benchmarks -- [part of a name]
string filter = args.Length > 0 ? args[0] : "";
Console.WriteLine($"{"",-40} {"median",12} {"new arrays",13} {"collector",10}");
Tensor.Seed(1);

Tensor matrix = Tensor.Randn(512, 512);
Measure("matmul 512x512", () => matrix.MatMul(matrix));
Tensor images = Tensor.Randn(64, 16, 28, 28), kernels = Tensor.Randn(32, 16, 3, 3), grouped = Tensor.Randn(16, 1, 3, 3);
Measure("conv 64x16x28x28, 32 filters 3x3", () => Convolution.Conv(images, kernels, null, 1, 1, 1, 1));
Parameter trained = new() { Value = kernels };
Tensor tracked = images.TrackGradient();
Measure("conv, forward and backward", () => Convolution.Conv(tracked, trained.Value, null, 1, 1, 1, 1).Sum().Backward());
Measure("depthwise conv", () => Convolution.Conv(images, grouped, null, 1, 1, 1, 16));
Tensor wide = Tensor.Randn(8, 96, 56, 56), trackedWide = wide.TrackGradient();
Parameter perChannel = new() { Value = Tensor.Randn(96, 1, 5, 5) };
Measure("depthwise conv 8x96x56x56, 5x5", () => Convolution.Conv(wide, perChannel.Value, null, 1, 2, 1, 96));
Tensor halving = Tensor.Randn(64, 32, 3, 3), photos = Tensor.Randn(8, 32, 80, 80).TrackGradient();
Parameter shrinking = new() { Value = halving };
Measure("conv stride 2, forward and backward", () => Convolution.Conv(photos, shrinking.Value, null, 2, 1, 1, 1).Sum().Backward());
Measure("depthwise conv 5x5, stride 2", () => Convolution.Conv(wide, perChannel.Value, null, 2, 2, 1, 96));
Measure("depthwise conv 5x5, forward and backward", () => Convolution.Conv(trackedWide, perChannel.Value, null, 1, 2, 1, 96).Sum().Backward());
Measure("max pool 2x2", () => Convolution.MaxPool(images, 2, 2, 0));
Measure("max pool, forward and backward", () => Convolution.MaxPool(tracked, 2, 2, 0).Sum().Backward());
Measure("relu", () => Activations.Relu(images));
Measure("batch norm, forward and backward", CreateStep(new BatchNorm(), images));
Measure("attention 16x128x128, 4 heads", CreateStep(new MultiHeadAttention(128, 4), Tensor.Randn(16, 128, 128)));
Measure("LeNet step, 64 digits", CreateStep(Networks.LeNet(10), Tensor.Randn(64, 1, 28, 28)));
Measure("small CNN step, 32 photos of 64x64", CreateStep(Networks.Cnn(10), Tensor.Randn(32, 3, 64, 64)));
MeasureLarge("GPT step, 16 texts of 128 tokens", () => CreateTextStep(
    new Gpt(2000, new TransformerOptions { Features = 128, Heads = 4, Layers = 4, MaxLength = 128 }), 2000, 16, 128, withAdapters: false));
// The sizes of SmolLM2-135M with random weights. Time and memory do not depend on their values.
MeasureLarge("LoRA step, 6 texts of 50 tokens", () => CreateTextStep(
    new Gpt(49152, new TransformerOptions { Features = 576, Heads = 9, Layers = 30, HiddenSize = 1536, MaxLength = 2048 }, modern: true, keyValueHeads: 3), 49152, 6, 50, withAdapters: true));
RandomCrop crop = new(28, 28, Border: 2);
Tensor digit = Tensor.Randn(1, 28, 28);
Random random = new(1);
Measure("random crop, 64 digits", () => {
    for (int i = 0; i < 64; i++) {
        ((ITransform) crop).Apply(digit, random);
    }
});

// One whole training step: forward, backward and update.
static Action CreateStep(Module model, Tensor input) {
    AdamW optimizer = new();
    return () => {
        model.ZeroGrad();
        model.Forward(input).Square().Mean().Backward();
        optimizer.Step(model.Parameters());
    };
}

// The same for a language model. With adapters, only small additions to its weights are trained.
static Action CreateTextStep(Gpt model, int vocabulary, int batch, int time, bool withAdapters) {
    Tensor tokens = (Tensor.Rand(batch, time + 1) * (vocabulary - 1)).Floor(), input = tokens.Slice(1, 0, time), target = tokens.Slice(1, 1, time + 1);
    if (withAdapters) {
        model.Predict(input.Slice(1, 0, 2));                    // creates the weights
        Adapters.Add(model, name => name.Contains("attention.query") || name.Contains("attention.value"));
    }
    AdamW optimizer = new();
    return () => {
        model.ZeroGrad();
        Losses.MaskedCrossEntropy(model.Forward(input), target).Backward();
        optimizer.Step([.. model.Parameters().Where(parameter => parameter.Grad is not null)]);
    };
}

// Creates something only if it is measured.
void MeasureLarge(string name, Func<Action> create) {
    if (name.Contains(filter, StringComparison.OrdinalIgnoreCase)) {
        Measure(name, create());
    }
}

void Measure(string name, Action run) {
    if (!name.Contains(filter, StringComparison.OrdinalIgnoreCase)) {
        return;
    }
    Stopwatch warmup = Stopwatch.StartNew();
    while (warmup.ElapsedMilliseconds < 1000) {                 // lets the runtime finish optimizing
        run();
    }
    List<double> times = [];
    long bytes = GC.GetTotalAllocatedBytes(precise: true);
    TimeSpan pause = GC.GetTotalPauseDuration();
    Stopwatch total = Stopwatch.StartNew();
    while (total.ElapsedMilliseconds < 1500 || times.Count < 5) {
        Stopwatch clock = Stopwatch.StartNew();
        run();
        times.Add(clock.Elapsed.TotalMilliseconds);
    }
    double share = (GC.GetTotalPauseDuration() - pause) / total.Elapsed, megabytes = (GC.GetTotalAllocatedBytes(precise: true) - bytes) / 1e6 / times.Count;
    times.Sort();
    Console.WriteLine($"{name,-40} {times[times.Count / 2],9:F2} ms {megabytes,10:F1} MB {100 * share,8:F1} %");
}
