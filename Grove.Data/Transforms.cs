using Grove.Core;

namespace Grove.Data;

/// <summary>A change made to one item, often at random. Images are [channels, height, width].</summary>
public interface ITransform {
    /// <summary>Makes the change.</summary>
    /// <param name="input">Tensor to change.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The changed tensor.</returns>
    Tensor Apply(Tensor input, Random random);
}

/// <summary>An image transform that moves pixels around, so boxes and masks must move too.</summary>
public interface IGeometricTransform : ITransform {
    /// <summary>Makes the random choices.</summary>
    /// <param name="height">Height of the image.</param>
    /// <param name="width">Width of the image.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The mapping, or null to leave the image as it is.</returns>
    Geometry? Choose(int height, int width, Random random);

    /// <inheritdoc/>
    Tensor ITransform.Apply(Tensor input, Random random) => Choose(input.Size(1), input.Size(2), random)?.Apply(input) ?? input;
}

/// <summary>Connects transforms to the loader.</summary>
public static class TransformExtensions {
    /// <summary>Applies a transform to the input of each sample and leaves the target alone.</summary>
    /// <param name="transform">Transform to use.</param>
    /// <returns>A function for the loader.</returns>
    public static Func<Sample, Random, Sample> OnInput(this ITransform transform)
        => (sample, random) => sample with { Input = transform.Apply(sample.Input, random) };

    /// <summary>Applies a transform to an image and moves its mask along. The target holds one class per pixel, [height, width].</summary>
    /// <param name="transform">Transform to use. Changes of color leave the mask alone.</param>
    /// <returns>A function for the loader.</returns>
    public static Func<Sample, Random, Sample> OnMask(this ITransform transform) => (sample, random) => {
        AnnotatedImage changed = new AnnotatedImage(sample.Input, Mask: sample.Target).Apply(transform, random);
        return new Sample(changed.Image, changed.Mask!);
    };

    /// <summary>Applies a transform to an image and moves its boxes along. The target is one row per object: class, left, top, right and bottom, as in <see cref="DetectionDataset"/>. Object masks from <see cref="DetectionDataset.WithMasks"/> move too.</summary>
    /// <param name="transform">Transform to use. Changes of color leave the boxes alone.</param>
    /// <returns>A function for the loader. Boxes that left the image are gone.</returns>
    public static Func<Sample, Random, Sample> OnBoxes(this ITransform transform) => (sample, random) => FromAnnotated(ToAnnotated(sample).Apply(transform, random));

    /// <summary>Joins an image with three random others from the same dataset, some of the time. The detector then sees more objects, smaller ones, and new neighbours.</summary>
    /// <param name="dataset">Training samples of a <see cref="DetectionDataset"/>. Pass only the training part.</param>
    /// <param name="height">Height of the result.</param>
    /// <param name="width">Width of the result.</param>
    /// <param name="probability">How often to join.</param>
    /// <param name="otherwise">Transform for images that are not joined, which must give the same size, or null to resize them.</param>
    /// <returns>A function for the loader.</returns>
    public static Func<Sample, Random, Sample> Mosaic(IDataset<Sample> dataset, int height, int width, float probability = 0.5f, ITransform? otherwise = null) => (sample, random)
        => FromAnnotated(random.NextSingle() < probability ? AnnotatedImage.Mosaic([ToAnnotated(sample), .. Enumerable.Range(0, 3).Select(_ => ToAnnotated(dataset[random.Next(dataset.Count)]))], height, width, random)
            : ToAnnotated(sample).Apply(otherwise ?? new Resize(height, width), random));

    static AnnotatedImage ToAnnotated(Sample sample) {
        if (sample is MultiSample named) {
            return named.Inputs.TryGetValue(DetectionDataset.ImageName, out Tensor? image) && named.Targets.TryGetValue(DetectionDataset.ObjectsName, out Tensor? objects) && named.Targets.TryGetValue(DetectionDataset.MasksName, out Tensor? masks)
                ? ToAnnotated(new Sample(image, objects)) with { Mask = masks, IsMaskOfBoxes = true }
                : throw new ArgumentException($"Samples with names need the input '{DetectionDataset.ImageName}' and the targets '{DetectionDataset.ObjectsName}' and '{DetectionDataset.MasksName}', as DetectionDataset.WithMasks gives them.", nameof(sample));
        }
        if (sample.Target.Rank is not 2 || sample.Target.Size(1) is not DetectionDataset.ObjectSize) {
            throw new ArgumentException($"Boxes need targets shaped [objects, {DetectionDataset.ObjectSize}], not [{string.Join(", ", sample.Target.Shape)}].", nameof(sample));
        }
        float[][] rows = [.. sample.Target.ToArray().Chunk(DetectionDataset.ObjectSize)];
        return new AnnotatedImage(sample.Input, Tensor.FromArray([.. rows.SelectMany(row => row[1..])], rows.Length, 4), [.. rows.Select(row => (int) row[0])]);
    }

    static Sample FromAnnotated(AnnotatedImage image) {
        float[] rows = [.. image.Boxes!.ToArray().Chunk(4).Zip(image.Labels!, (box, label) => (float[]) [label, .. box]).SelectMany(row => row)];
        Tensor objects = Tensor.FromArray(rows, image.Labels!.Length, DetectionDataset.ObjectSize);
        return image.Mask is null ? new Sample(image.Image, objects)
            : new MultiSample(new Dictionary<string, Tensor> { [DetectionDataset.ImageName] = image.Image }, new Dictionary<string, Tensor> { [DetectionDataset.ObjectsName] = objects, [DetectionDataset.MasksName] = image.Mask });
    }

    /// <summary>Applies a transform to one named input of each <see cref="MultiSample"/>.</summary>
    /// <param name="transform">Transform to use.</param>
    /// <param name="name">Name of the input.</param>
    /// <returns>A function for the loader.</returns>
    public static Func<Sample, Random, Sample> OnInput(this ITransform transform, string name) => (sample, random) => sample is MultiSample named
        ? named.WithInput(name, transform.Apply(named.Inputs.GetValueOrDefault(name) ?? named.Input, random))
        : throw new ArgumentException("Only a MultiSample has named inputs.", nameof(sample));

    /// <summary>Runs one function for the loader after another, for example to prepare two inputs in different ways.</summary>
    /// <param name="first">Runs first.</param>
    /// <param name="second">Gets the result of the first.</param>
    /// <returns>Both in one.</returns>
    public static Func<Sample, Random, Sample> Then(this Func<Sample, Random, Sample> first, Func<Sample, Random, Sample> second) => (sample, random) => second(first(sample, random), random);
}

/// <summary>Runs any function as a transform.</summary>
/// <remarks>Use it for a change that Grove does not have. For the usual ones, see <see cref="RandomHorizontalFlip"/>, <see cref="ColorJitter"/> and <see cref="RandomResizedCrop"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="FunctionTransform" /></example>
public sealed class FunctionTransform : ITransform {
    private readonly Func<Tensor, Random, Tensor> function;

    /// <summary>Creates the transform.</summary>
    /// <param name="function">Function to run.</param>
    public FunctionTransform(Func<Tensor, Random, Tensor> function) => this.function = function;

    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => function(input, random);
}

/// <summary>Runs transforms one after another.</summary>
/// <remarks>Use it to change training images a little differently in every epoch, so that the model learns from more variety. Do not change validation images at random, only resize them. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="Compose" /></example>
public sealed class Compose : ITransform {
    /// <summary>Creates the pipeline.</summary>
    /// <param name="steps">Transforms in order.</param>
    public Compose(params ITransform[] steps) => Steps = steps;

    /// <summary>The transforms in order.</summary>
    public IReadOnlyList<ITransform> Steps { get; }

    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => Steps.Aggregate(input, (current, step) => step.Apply(current, random));
}

/// <summary>Runs a transform only some of the time.</summary>
public sealed class RandomApply : ITransform {
    /// <summary>Creates the wrapper.</summary>
    /// <param name="step">Transform to run.</param>
    /// <param name="probability">Chance of running it.</param>
    public RandomApply(ITransform step, float probability) {
        Step = step;
        Probability = probability;
    }

    /// <summary>The wrapped transform.</summary>
    public ITransform Step { get; }

    /// <summary>Chance of running it.</summary>
    public float Probability { get; }

    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => random.NextSingle() < Probability ? Step.Apply(input, random) : input;
}

/// <summary>Runs one transform picked at random.</summary>
public sealed class OneOf : ITransform {
    /// <summary>Creates the choice.</summary>
    /// <param name="options">Transforms to pick from, all equally likely.</param>
    public OneOf(params ITransform[] options) => Options = options;

    /// <summary>The transforms to pick from.</summary>
    public IReadOnlyList<ITransform> Options { get; }

    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => Options[random.Next(Options.Count)].Apply(input, random);
}

/// <summary>Changes the size.</summary>
/// <remarks>Use it for validation and prediction, and wherever all images must have one size. It changes the proportions. <see cref="ResizeShortSide"/> keeps them. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ImageFolder" /></example>
/// <param name="Height">New height.</param>
/// <param name="Width">New width.</param>
public sealed record Resize(int Height, int Width) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random) => Geometry.Rectangle(0, 0, width, height, Height, Width);
}

/// <summary>Changes the size and keeps the proportions, so that the shorter side gets a fixed length.</summary>
/// <param name="Length">New length of the shorter side.</param>
/// <param name="OnlyShrink">Leave smaller images as they are.</param>
public sealed record ResizeShortSide(int Length, bool OnlyShrink = false) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random) {
        double scale = (double) Length / Math.Min(height, width);
        if (OnlyShrink && scale >= 1) {
            return null;
        }
        return Geometry.Rectangle(0, 0, width, height, (int) Math.Round(height * scale), (int) Math.Round(width * scale));
    }
}

/// <summary>Adds an empty border.</summary>
/// <param name="Amount">Pixels on each side.</param>
public sealed record AddBorder(int Amount) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random)
        => Geometry.Rectangle(-Amount, -Amount, width + 2 * Amount, height + 2 * Amount, height + 2 * Amount, width + 2 * Amount);
}

/// <summary>Cuts out the middle. Images that are too small get an empty border.</summary>
/// <param name="Height">New height.</param>
/// <param name="Width">New width.</param>
public sealed record CenterCrop(int Height, int Width) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random)
        => Geometry.Rectangle(Math.Floor((width - Width) / 2.0), Math.Floor((height - Height) / 2.0), Width, Height, Height, Width);
}

/// <summary>Cuts out a random part.</summary>
/// <param name="Height">New height.</param>
/// <param name="Width">New width.</param>
/// <param name="Border">Empty pixels added on each side first.</param>
public sealed record RandomCrop(int Height, int Width, int Border = 0) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random) {
        int Start(int size, int wanted) => size + 2 * Border >= wanted ? random.Next(size + 2 * Border - wanted + 1) - Border : (size - wanted) / 2;
        int top = Start(height, Height), left = Start(width, Width);
        return Geometry.Rectangle(left, top, Width, Height, Height, Width);
    }
}

/// <summary>Cuts out a part of random size and proportions and stretches it to a fixed size.</summary>
/// <remarks>The most useful single augmentation for photos. Raise <c>SmallestShare</c> if objects are small or lie at the edge. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="Compose" /></example>
/// <param name="Height">New height.</param>
/// <param name="Width">New width.</param>
/// <param name="SmallestShare">Smallest part of the image area to use.</param>
/// <param name="LargestStretch">Largest change of the proportions.</param>
public sealed record RandomResizedCrop(int Height, int Width, float SmallestShare = 0.08f, float LargestStretch = 4f / 3) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random) {
        for (int attempt = 0; attempt < 10; attempt++) {
            double area = height * width * (SmallestShare + (1 - SmallestShare) * random.NextDouble());
            double ratio = Math.Exp((2 * random.NextDouble() - 1) * Math.Log(LargestStretch));
            double cropWidth = Math.Round(Math.Sqrt(area * ratio)), cropHeight = Math.Round(Math.Sqrt(area / ratio));
            if (cropWidth >= 1 && cropHeight >= 1 && cropWidth <= width && cropHeight <= height) {
                return Geometry.Rectangle(random.Next(width - (int) cropWidth + 1), random.Next(height - (int) cropHeight + 1), cropWidth, cropHeight, Height, Width);
            }
        }
        double side = Math.Min(height, width);
        return Geometry.Rectangle((width - side) / 2, (height - side) / 2, side, side, Height, Width);
    }
}

/// <summary>Mirrors left and right.</summary>
/// <remarks>Good for most photos. Do not use it if left and right matter, as in texts, digits or traffic signs. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="Compose" /></example>
/// <param name="Probability">Chance of doing it.</param>
public sealed record RandomHorizontalFlip(float Probability = 0.5f) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random)
        => random.NextSingle() < Probability ? Geometry.Rectangle(width, 0, -width, height, height, width) : null;
}

/// <summary>Mirrors top and bottom.</summary>
/// <remarks>Good for pictures without a natural top, such as satellite and microscope images. Photos of daily life are rarely upside down. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <param name="Probability">Chance of doing it.</param>
public sealed record RandomVerticalFlip(float Probability = 0.5f) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random)
        => random.NextSingle() < Probability ? Geometry.Rectangle(0, height, width, -height, height, width) : null;
}

/// <summary>Turns, moves, scales and slants by random amounts.</summary>
/// <param name="Degrees">Largest rotation in either direction.</param>
/// <param name="Move">Largest move as a share of the image size.</param>
/// <param name="Scale">Largest change of size: 0.2 means 0.8 to 1.2.</param>
/// <param name="Shear">Largest slant in degrees.</param>
public sealed record RandomAffine(float Degrees = 0, float Move = 0, float Scale = 0, float Shear = 0) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random) {
        double Draw(double limit) => limit * (2 * random.NextDouble() - 1);
        return Geometry.Affine(height, width, Draw(Degrees), 1 + Draw(Scale), Draw(Shear), Draw(Move) * width, Draw(Move) * height);
    }
}

/// <summary>Views the image from a random angle by moving its corners inward.</summary>
/// <param name="Strength">Largest move of a corner as a share of half the image size, below 1.</param>
/// <param name="Probability">Chance of doing it.</param>
public sealed record RandomPerspective(float Strength = 0.5f, float Probability = 0.5f) : IGeometricTransform {
    /// <inheritdoc/>
    public Geometry? Choose(int height, int width, Random random) {
        if (random.NextSingle() >= Probability) {
            return null;
        }
        double X() => Strength * width / 2 * random.NextDouble();
        double Y() => Strength * height / 2 * random.NextDouble();
        return Geometry.Perspective(height, width, [X(), Y(), width - X(), Y(), width - X(), height - Y(), X(), height - Y()]);
    }
}

/// <summary>Bends the image like rubber. Boxes cannot follow it, but masks can.</summary>
/// <remarks>Use it for tissue, handwriting and other soft shapes. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <param name="Strength">Typical move in pixels.</param>
/// <param name="Smoothness">Larger values bend in wider waves.</param>
public sealed record ElasticDeform(float Strength = 3, float Smoothness = 5) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => ImageTransforms.Displace(input, DrawField(input.Size(1), input.Size(2), random), nearest: false);

    /// <summary>Draws the move of every pixel.</summary>
    /// <param name="height">Height of the image.</param>
    /// <param name="width">Width of the image.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>Moves along x and y, [2, height, width].</returns>
    public Tensor DrawField(int height, int width, Random random) {
        Tensor field = ImageTransforms.Blur(SyntheticData.Normal(random, 2, height, width), Smoothness);
        return field * (Strength / MathF.Max(field.Square().Mean().Sqrt().Item(), 1e-12f));
    }
}

/// <summary>Subtracts the mean and divides by the standard deviation of each channel.</summary>
/// <param name="Mean">Mean per channel.</param>
/// <param name="StandardDeviation">Standard deviation per channel.</param>
public sealed record Normalize(float[] Mean, float[] StandardDeviation) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random)
        => ImageTransforms.Normalize(input, Tensor.FromArray(Mean, Mean.Length, 1, 1), Tensor.FromArray(StandardDeviation, StandardDeviation.Length, 1, 1));
}

/// <summary>Changes brightness, contrast, saturation and hue by random amounts.</summary>
/// <remarks>Use it if light and cameras differ. Do not change the hue if color decides the class. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="Compose" /></example>
/// <param name="Brightness">Largest change: 0.4 means a factor of 0.6 to 1.4.</param>
/// <param name="Contrast">Largest change of the contrast factor.</param>
/// <param name="Saturation">Largest change of the saturation factor. Needs a color image.</param>
/// <param name="Hue">Largest turn of the color wheel, up to 0.5 for half of it. Needs a color image.</param>
public sealed record ColorJitter(float Brightness = 0, float Contrast = 0, float Saturation = 0, float Hue = 0) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) {
        float Draw(float limit) => limit * (2 * random.NextSingle() - 1);
        input = Brightness is 0 ? input : ImageTransforms.Brightness(input, 1 + Draw(Brightness));
        input = Contrast is 0 ? input : ImageTransforms.Contrast(input, 1 + Draw(Contrast));
        input = Saturation is 0 ? input : ImageTransforms.Saturation(input, 1 + Draw(Saturation));
        return Hue is 0 ? input : ImageTransforms.Hue(input, Draw(Hue));
    }
}

/// <summary>Removes the color some of the time. The number of channels stays.</summary>
/// <param name="Probability">Chance of doing it.</param>
public sealed record RandomGrayscale(float Probability = 0.1f) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => random.NextSingle() < Probability ? ImageTransforms.Saturation(input, 0) : input;
}

/// <summary>Blurs by a random amount.</summary>
/// <param name="Smallest">Smallest radius in pixels.</param>
/// <param name="Largest">Largest radius in pixels.</param>
public sealed record RandomBlur(float Smallest = 0.1f, float Largest = 2) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => ImageTransforms.Blur(input, Smallest + (Largest - Smallest) * random.NextSingle());
}

/// <summary>Adds Gaussian noise.</summary>
/// <param name="Strength">Standard deviation of the noise.</param>
public sealed record RandomNoise(float Strength = 0.05f) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => input + Strength * SyntheticData.Normal(random, input.Shape);
}

/// <summary>Empties square holes at random places.</summary>
/// <param name="Size">Side of each hole. Holes may reach over the edge.</param>
/// <param name="Holes">Number of holes.</param>
public sealed record Cutout(int Size, int Holes = 1) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) {
        for (int hole = 0; hole < Holes; hole++) {
            input = ImageTransforms.Erase(input, random.Next(input.Size(1)) - Size / 2, random.Next(input.Size(2)) - Size / 2, Size, Size);
        }
        return input;
    }
}

/// <summary>Empties a rectangle of random size and proportions.</summary>
/// <remarks>Use it if objects are often partly hidden. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <param name="Probability">Chance of doing it.</param>
/// <param name="SmallestShare">Smallest erased part of the image area.</param>
/// <param name="LargestShare">Largest erased part of the image area.</param>
public sealed record RandomErasing(float Probability = 0.5f, float SmallestShare = 0.02f, float LargestShare = 0.33f) : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) {
        if (random.NextSingle() >= Probability) {
            return input;
        }
        int height = input.Size(1), width = input.Size(2);
        double area = height * width * (SmallestShare + (LargestShare - SmallestShare) * random.NextDouble());
        double ratio = Math.Exp((2 * random.NextDouble() - 1) * Math.Log(3));
        int holeHeight = Math.Clamp((int) Math.Round(Math.Sqrt(area / ratio)), 1, height), holeWidth = Math.Clamp((int) Math.Round(Math.Sqrt(area * ratio)), 1, width);
        return ImageTransforms.Erase(input, random.Next(height - holeHeight + 1), random.Next(width - holeWidth + 1), holeHeight, holeWidth);
    }
}

/// <summary>Applies a few random changes of the same strength.</summary>
/// <remarks>Use it if you want to control the strength. <see cref="TrivialAugment"/> needs no settings. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <param name="Count">Changes per image.</param>
/// <param name="Strength">From 0 for no change to 1 for the strongest.</param>
public sealed record RandAugment(int Count = 2, float Strength = 0.3f) : ITransform {
    /// <summary>All changes. Each takes an image, a strength from 0 to 1, and a direction of 1 or -1.</summary>
    static readonly Func<Tensor, float, int, Tensor>[] Changes = [
        (image, _, _) => image,
        (image, strength, sign) => ImageTransforms.Brightness(image, 1 + 0.9f * sign * strength),
        (image, strength, sign) => ImageTransforms.Contrast(image, 1 + 0.9f * sign * strength),
        (image, strength, sign) => image.Size(0) is 3 ? ImageTransforms.Saturation(image, 1 + 0.9f * sign * strength) : image,
        (image, strength, sign) => ImageTransforms.Sharpen(image, 0.9f * sign * strength),
        (image, strength, _) => ImageTransforms.Solarize(image, 1 - strength),
        (image, strength, _) => ImageTransforms.Posterize(image, 8 - (int) MathF.Round(4 * strength)),
        (image, _, _) => ImageTransforms.Equalize(image),
        (image, strength, sign) => Geometry.Affine(image.Size(1), image.Size(2), degrees: 30 * sign * strength).Apply(image),
        (image, strength, sign) => Geometry.Affine(image.Size(1), image.Size(2), shearDegrees: 17 * sign * strength).Apply(image),
        (image, strength, sign) => Geometry.Affine(image.Size(1), image.Size(2), moveX: 0.45 * sign * strength * image.Size(2)).Apply(image),
        (image, strength, sign) => Geometry.Affine(image.Size(1), image.Size(2), moveY: 0.45 * sign * strength * image.Size(1)).Apply(image)
    ];

    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) {
        for (int i = 0; i < Count; i++) {
            input = ApplyRandomChange(input, Strength, random);
        }
        return input;
    }

    /// <summary>Applies one change picked at random.</summary>
    /// <param name="image">Image to change.</param>
    /// <param name="strength">From 0 to 1.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The changed image.</returns>
    internal static Tensor ApplyRandomChange(Tensor image, float strength, Random random)
        => Changes[random.Next(Changes.Length)](image, strength, random.Next(2) * 2 - 1);
}

/// <summary>Applies one random change of random strength. It has nothing to tune.</summary>
/// <remarks>A good first choice if you do not want to pick augmentations by hand. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
public sealed record TrivialAugment : ITransform {
    /// <inheritdoc/>
    public Tensor Apply(Tensor input, Random random) => RandAugment.ApplyRandomChange(input, random.NextSingle(), random);
}
