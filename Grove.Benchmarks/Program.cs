using System.Diagnostics;
using Grove.Core;
using Grove.Data;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;

// Run with: dotnet run -c Release --project Grove.Benchmarks -- [part of a name]
string filter = args.Length > 0 ? args[0] : "";
Tensor.Seed(1);

Tensor matrix = Tensor.Randn(512, 512);
Measure("matmul 512x512", () => matrix.MatMul(matrix));
Tensor images = Tensor.Randn(64, 16, 28, 28), kernels = Tensor.Randn(32, 16, 3, 3), grouped = Tensor.Randn(16, 1, 3, 3);
Measure("conv 64x16x28x28, 32 filters 3x3", () => Convolution.Conv(images, kernels, null, 1, 1, 1, 1));
Parameter trained = new() { Value = kernels };
Tensor tracked = images.TrackGradient();
Measure("conv, forward and backward", () => Convolution.Conv(tracked, trained.Value, null, 1, 1, 1, 1).Sum().Backward());
Measure("depthwise conv", () => Convolution.Conv(images, grouped, null, 1, 1, 1, 16));
Measure("max pool 2x2", () => Convolution.MaxPool(images, 2, 2, 0));
Measure("max pool, forward and backward", () => Convolution.MaxPool(tracked, 2, 2, 0).Sum().Backward());
Measure("relu", () => Activations.Relu(images));
Measure("batch norm, forward and backward", CreateStep(new BatchNorm(), images));
Measure("attention 16x128x128, 4 heads", CreateStep(new MultiHeadAttention(128, 4), Tensor.Randn(16, 128, 128)));
Measure("LeNet step, 64 digits", CreateStep(Networks.LeNet(10), Tensor.Randn(64, 1, 28, 28)));
Measure("small CNN step, 32 photos of 64x64", CreateStep(Networks.Cnn(10), Tensor.Randn(32, 3, 64, 64)));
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

void Measure(string name, Action run) {
    if (!name.Contains(filter, StringComparison.OrdinalIgnoreCase)) {
        return;
    }
    Stopwatch warmup = Stopwatch.StartNew();
    while (warmup.ElapsedMilliseconds < 1000) {                 // lets the runtime finish optimizing
        run();
    }
    List<double> times = [];
    Stopwatch total = Stopwatch.StartNew();
    while (total.ElapsedMilliseconds < 1500 || times.Count < 5) {
        Stopwatch clock = Stopwatch.StartNew();
        run();
        times.Add(clock.Elapsed.TotalMilliseconds);
    }
    times.Sort();
    Console.WriteLine($"{name,-40} {times[times.Count / 2],9:F2} ms");
}
