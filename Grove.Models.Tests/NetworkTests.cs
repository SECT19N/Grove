using Grove.Data;
using Grove.Metrics;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

namespace Grove.Models.Tests;

/// <summary>Tests for neural networks.</summary>
public class NetworkTests {
    static int Count(Module model) => model.Parameters().Sum(weight => weight.Value.ToArray().Length);

    /// <summary>Output shapes, and weight counts known from the papers.</summary>
    [Fact]
    public void ShapesAndSizes() {
        Module lenet = Networks.LeNet(10);
        Assert.Equal([2, 10], lenet.Forward(Tensor.Randn(2, 1, 28, 28)).Shape);
        Assert.Equal(61_706, Count(lenet));
        Module resnet = Networks.ResNet(1000, smallImages: false);
        resnet.Build(Tensor.Zeros(1, 3, 64, 64));
        Assert.Equal(11_689_512, Count(resnet));                 // ResNet-18
        Assert.Equal([1, 7], Networks.ResNet(7, [1, 1], filters: 8).Forward(Tensor.Randn(1, 3, 17, 20)).Shape);
        Assert.Equal([3, 5], Networks.Cnn(5).Forward(Tensor.Randn(3, 3, 33, 40)).Shape);
        Assert.Equal([3, 2], Networks.Mlp([8, 8], 2, () => new Tanh(), 0.1f, normalize: true).Forward(Tensor.Randn(3, 4)).Shape);
        UNet unet = new(3, filters: 4, depth: 2);
        Assert.Equal([1, 3, 16, 12], unet.Forward(Tensor.Randn(1, 1, 16, 12)).Shape);
        Assert.Equal([1, 3, 15, 13], unet.Forward(Tensor.Randn(1, 1, 15, 13)).Shape);        // odd sizes are filled up inside
    }

    /// <summary>Images with a bright bar, and where the bar is.</summary>
    static (Tensor Images, Tensor Labels, Tensor Masks) Bars(int count) {
        Random random = new(1);
        float[] images = new float[count * 64], masks = new float[count * 64], labels = new float[count];
        for (int i = 0; i < count; i++) {
            labels[i] = i % 2;                                   // 0 lies, 1 stands
            int place = random.Next(8);
            for (int pixel = 0; pixel < 64; pixel++) {
                bool inBar = (i % 2 is 0 ? pixel / 8 : pixel % 8) == place;
                masks[i * 64 + pixel] = inBar ? 1 : 0;
                images[i * 64 + pixel] = (inBar ? 1 : 0) + 0.3f * RandomOps.Normal(random);
            }
        }
        return (Tensor.FromArray(images, count, 1, 8, 8), Tensor.FromArray(labels, count), Tensor.FromArray(masks, count, 8, 8));
    }

    /// <summary>Small CNNs learn to tell lying from standing bars.</summary>
    [Fact]
    public void ConvolutionalNetworksLearn() {
        (Tensor images, Tensor labels, _) = Bars(200);
        TensorDataset data = new(images, labels);
        Subset<Sample>[] parts = DatasetSplit.Random(data, new Random(1), 0.7, 0.3);
        foreach (Module model in (Module[]) [Networks.Cnn(2, [8, 16]), Networks.ResNet(2, [1, 1], filters: 8)]) {
            Tensor.Seed(1);
            List<EpochResult> history = new Trainer(model, new CrossEntropyLoss(), new AdamW(0.01f), new TrainingOptions { Epochs = 12, Metrics = [new Accuracy()] })
                .Fit(new DataLoader(parts[0], 20, shuffle: true), new DataLoader(parts[1], 30));
            Assert.True(history[^1].Metrics["accuracy"] > 0.95, $"{history[^1].Metrics["accuracy"]}");
        }
    }

    /// <summary>A small U-Net marks the bar.</summary>
    [Fact]
    public void SegmentationLearns() {
        (Tensor images, _, Tensor masks) = Bars(60);
        Tensor.Seed(1);
        List<EpochResult> history = new Trainer(new UNet(2, filters: 8, depth: 2), new PixelCrossEntropyLoss(), new Adam(0.01f),
            new TrainingOptions { Epochs = 15, Metrics = [ConfusionMetric.MeanIou(2)] }).Fit(new DataLoader(new TensorDataset(images, masks), 10, shuffle: true));
        Assert.True(history[^1].Metrics["iou"] > 0.9, $"{history[^1].Metrics["iou"]}");
    }

    /// <summary>A U-Net on another network handles any size, skipped sizes, and layers for whole images, and it learns.</summary>
    [Fact]
    public void SegmentsOnABackbone() {
        Tensor.Seed(1);
        Sequential backbone = Sequential.Named(("colors", new NormalizeChannels([0.5f], [0.5f])), ("stem", new Sequential(new Conv2D(4, 3, 2, 1), new Relu(), new MaxPool2D(2))),
                                               ("stage1", new ResidualBlock(8)), ("stage2", new ResidualBlock(8, 2)), ("pool", new GlobalAvgPool()));
        Assert.Equal([33, 8, 4], BackboneUNet.Levels(backbone, Tensor.Rand(1, 1, 33, 40)).Select(level => level.Size(2)));
        BackboneUNet model = new(backbone, 2, [12, 8]);
        Assert.Equal([2, 2, 33, 40], model.Forward(Tensor.Rand(2, 1, 33, 40)).Shape);
        Assert.Same(backbone.Parameters().First(), model.Parameters().First());
        Assert.Throws<ArgumentException>(() => UNet.On(new Sequential(new Conv2D(2, 3, padding: 1)), 2).Forward(Tensor.Rand(1, 1, 8, 8)));

        (Tensor images, _, Tensor masks) = Bars(60);
        double overlap = new Trainer(model, new PixelOverlapLoss(), new Adam(0.01f), new TrainingOptions { Epochs = 15, Metrics = [ConfusionMetric.MeanIou(2)] })
            .Fit(new DataLoader(new TensorDataset(images, masks), 10, shuffle: true))[^1].Metrics["iou"];
        Assert.True(overlap > 0.9, $"{overlap}");
    }

    /// <summary>Both autoencoders rebuild simple data much better than its mean does.</summary>
    [Fact]
    public void AutoencodersRebuild() {
        Tensor.Seed(1);
        Tensor data = Tensor.Randn(256, 2).MatMul(Tensor.Randn(2, 8));          // eight columns, but only two degrees of freedom
        DataLoader loader = new(new TensorDataset(data, data), 32, shuffle: true);
        float variance = data.Square().Mean().Item();
        Autoencoder plain = new(Networks.Mlp([16], 2), Networks.Mlp([16], 8));
        double loss = new Trainer(plain, new MseLoss(), new Adam(0.01f), new TrainingOptions { Epochs = 40 }).Fit(loader)[^1].TrainingLoss;
        Assert.True(loss < 0.1 * variance, $"{loss} of {variance}");
        Vae vae = new(Networks.Mlp([16], 4), Networks.Mlp([16], 8), codeSize: 2);
        Trainer trainer = new(vae, new VaeLoss(vae, beta: 0.05f), new Adam(0.01f), new TrainingOptions { Epochs = 40 });
        trainer.Fit(loader);
        Assert.True(Losses.Mse(trainer.Predict(data), data).Item() < 0.15 * variance);
        Assert.Equal([5, 8], vae.Sample(5).Shape);
    }
}
