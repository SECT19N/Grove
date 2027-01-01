using Grove.Core;

namespace Grove.Data;

/// <summary>Blends random pairs of samples and their labels. Pass Apply to the loader as batch transform.</summary>
/// <remarks>Use it if a network for images is much better on the training data than on new data. <see cref="CutMix"/> is the other common choice. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="MixUp" /></example>
/// <param name="ClassCount">Number of classes. Targets become one share per class, for a soft cross-entropy.</param>
/// <param name="Alpha">Small values keep one of the two samples dominant.</param>
public sealed record MixUp(int ClassCount, float Alpha = 0.2f) {
    /// <summary>Number of classes of further targets, by name, for a <see cref="MultiSample"/>. ClassCount is for the first target. Targets that are numbers, shaped [batch, numbers], are mixed as they are and need no entry.</summary>
    public IReadOnlyDictionary<string, int>? OtherClasses { get; init; }

    /// <summary>Mixes a batch.</summary>
    /// <param name="batch">Inputs and class ids.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>Mixed inputs, and targets shaped [batch, classes].</returns>
    public Sample Apply(Sample batch, Random random) {
        float share = RandomOps.Beta(Alpha, Alpha, random);
        Tensor partner = BatchMixing.RandomOrder(batch.Input.Size(0), random);
        return BatchMixing.Mix(batch, ClassCount, OtherClasses, null, Blend, Blend);

        Tensor Blend(Tensor values) => share * values + (1 - share) * values.IndexSelect(0, partner);
    }
}

/// <summary>Pastes a rectangle of one image into another and mixes the labels by area. Pass Apply to the loader as batch transform.</summary>
/// <remarks>Use it like <see cref="MixUp"/>, if a network for images is much better on the training data than on new data. The pieces stay natural pictures. It replaces <c>MixUp</c> in the example. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="MixUp" /></example>
/// <param name="ClassCount">Number of classes. Targets become one share per class, for a soft cross-entropy.</param>
/// <param name="Alpha">1 makes every rectangle size equally likely.</param>
public sealed record CutMix(int ClassCount, float Alpha = 1) {
    /// <summary>Number of classes of further targets, by name, for a <see cref="MultiSample"/>. ClassCount is for the first target. Targets that are numbers, shaped [batch, numbers], are mixed as they are and need no entry.</summary>
    public IReadOnlyDictionary<string, int>? OtherClasses { get; init; }

    /// <summary>Name of the input that holds the images, for a <see cref="MultiSample"/>, or null for the first one. All other inputs are blended by the same share, so they must hold numbers and not ids.</summary>
    public string? Image { get; init; }

    /// <summary>Mixes a batch.</summary>
    /// <param name="batch">Images [batch, channels, height, width] and class ids.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>Mixed images, and targets shaped [batch, classes].</returns>
    public Sample Apply(Sample batch, Random random) {
        Tensor images = BatchMixing.ImagesOf(batch, Image);
        int height = images.Size(2), width = images.Size(3);
        double side = Math.Sqrt(1 - RandomOps.Beta(Alpha, Alpha, random));
        int centerY = random.Next(height), centerX = random.Next(width), halfHeight = (int) (side * height / 2), halfWidth = (int) (side * width / 2);
        int top = Math.Max(0, centerY - halfHeight), bottom = Math.Min(height, centerY + halfHeight);
        int left = Math.Max(0, centerX - halfWidth), right = Math.Min(width, centerX + halfWidth);
        Tensor pasted = BatchMixing.Inside(height, top, bottom).Unsqueeze(1) * BatchMixing.Inside(width, left, right);
        float share = 1 - (float) (bottom - top) * (right - left) / (height * width);
        Tensor partner = BatchMixing.RandomOrder(images.Size(0), random);
        return BatchMixing.Mix(batch, ClassCount, OtherClasses, Image, own => Tensor.Where(pasted, own.IndexSelect(0, partner), own), values => share * values + (1 - share) * values.IndexSelect(0, partner));
    }
}

/// <summary>Joins four images around a random point and mixes the labels by area. Pass Apply to the loader as batch transform.</summary>
/// <param name="ClassCount">Number of classes. Targets become one share per class, for a soft cross-entropy.</param>
public sealed record MosaicMix(int ClassCount) {
    /// <summary>Number of classes of further targets, by name, for a <see cref="MultiSample"/>. ClassCount is for the first target. Targets that are numbers, shaped [batch, numbers], are mixed as they are and need no entry.</summary>
    public IReadOnlyDictionary<string, int>? OtherClasses { get; init; }

    /// <summary>Name of the input that holds the images, for a <see cref="MultiSample"/>, or null for the first one. All other inputs are blended by the same share, so they must hold numbers and not ids.</summary>
    public string? Image { get; init; }

    /// <summary>Mixes a batch.</summary>
    /// <param name="batch">Images [batch, channels, height, width] and class ids.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>Mixed images, and targets shaped [batch, classes].</returns>
    public Sample Apply(Sample batch, Random random) {
        Tensor images = BatchMixing.ImagesOf(batch, Image);
        int count = images.Size(0), height = images.Size(2), width = images.Size(3);
        int splitY = random.Next(height / 4, height * 3 / 4 + 1), splitX = random.Next(width / 4, width * 3 / 4 + 1);
        List<(Tensor Area, Tensor Partner, float Share)> parts = [];
        for (int part = 1; part < 4; part++) {
            (int top, int bottom) = part >= 2 ? (splitY, height) : (0, splitY);
            (int left, int right) = part % 2 is 1 ? (splitX, width) : (0, splitX);
            Tensor area = BatchMixing.Inside(height, top, bottom).Unsqueeze(1) * BatchMixing.Inside(width, left, right);
            parts.Add((area, BatchMixing.RandomOrder(count, random), (float) (bottom - top) * (right - left) / (height * width)));
        }
        return BatchMixing.Mix(batch, ClassCount, OtherClasses, Image,
                               own => parts.Aggregate(own, (result, part) => Tensor.Where(part.Area, own.IndexSelect(0, part.Partner), result)),
                               values => parts.Aggregate(values, (result, part) => result + part.Share * (values.IndexSelect(0, part.Partner) - values)));
    }
}

/// <summary>Helpers shared by the batch mixers.</summary>
static class BatchMixing {
    /// <summary>Mixes everything in a batch: the images in one way, and all other inputs and the targets in the other.</summary>
    public static Sample Mix(Sample batch, int classCount, IReadOnlyDictionary<string, int>? otherClasses, string? image, Func<Tensor, Tensor> mixImages, Func<Tensor, Tensor> blend) {
        if (batch is not MultiSample named) {
            return new Sample(mixImages(batch.Input), blend(Shares(batch.Target, classCount)));
        }
        string firstInput = named.Inputs.Keys.First(), firstTarget = named.Targets.Keys.First();
        return new MultiSample(named.Inputs.ToDictionary(entry => entry.Key, entry => entry.Key == (image ?? firstInput) ? mixImages(entry.Value) : blend(entry.Value)),
                               named.Targets.ToDictionary(entry => entry.Key, entry => blend(Ready(entry.Key, entry.Value))));

        Tensor Ready(string name, Tensor target) {
            if (otherClasses is not null && otherClasses.TryGetValue(name, out int count)) {
                return Shares(target, count);
            }
            return name == firstTarget ? Shares(target, classCount) : target.Rank > 1 ? target
                : throw new ArgumentException($"The target '{name}' may be a class or a number. For a class, add its number of classes to OtherClasses. For a number, shape it [1] in each sample.");
        }
    }

    /// <summary>The input with the given name, or the first one.</summary>
    public static Tensor ImagesOf(Sample batch, string? name) => name is null ? batch.Input : batch is MultiSample named && named.Inputs.TryGetValue(name, out Tensor? images) ? images
        : throw new ArgumentException($"The batch has no input called '{name}'.");

    /// <summary>A random partner for each sample.</summary>
    public static Tensor RandomOrder(int count, Random random) {
        float[] order = [.. Enumerable.Range(0, count).Select(i => (float) i)];
        random.Shuffle(order);
        return Tensor.FromArray(order, count);
    }

    /// <summary>One share per class. Targets that already have shares are kept.</summary>
    public static Tensor Shares(Tensor targets, int classCount) => targets.Rank is 1 ? targets.OneHot(classCount) : targets;

    /// <summary>1 for positions from start up to but not including end.</summary>
    public static Tensor Inside(int size, int start, int end) => Tensor.Arange(size).Ge(start) * Tensor.Arange(size).Lt(end);
}

/// <summary>An image together with what is marked in it.</summary>
/// <param name="Image">Tensor shaped [channels, height, width].</param>
/// <param name="Boxes">Left, top, right and bottom of each object in pixels, [boxes, 4], or null.</param>
/// <param name="Labels">Class of each box, or null.</param>
/// <param name="Mask">Class of each pixel, [height, width], or null. See also <see cref="IsMaskOfBoxes"/>.</param>
public sealed record AnnotatedImage(Tensor Image, Tensor? Boxes = null, int[]? Labels = null, Tensor? Mask = null) {
    /// <summary>The mask does not hold classes, but the row of the box that each pixel belongs to, counted from 1, or 0. If boxes disappear, the others get new numbers.</summary>
    public bool IsMaskOfBoxes { get; init; }

    /// <summary>Changes the image and moves the boxes and the mask along.</summary>
    /// <param name="transform">Any image transform. Pipelines and random choices work too.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The changed image. Boxes that left it are gone.</returns>
    public AnnotatedImage Apply(ITransform transform, Random random) => transform switch {
        Compose pipeline => pipeline.Steps.Aggregate(this, (current, step) => current.Apply(step, random)),
        RandomApply maybe => random.NextSingle() < maybe.Probability ? Apply(maybe.Step, random) : this,
        OneOf choice => Apply(choice.Options[random.Next(choice.Options.Count)], random),
        IGeometricTransform geometric => geometric.Choose(Image.Size(1), Image.Size(2), random) is Geometry geometry ? Apply(geometry) : this,
        ElasticDeform elastic => Bend(elastic, random),
        RandAugment or TrivialAugment when Boxes is not null || Mask is not null
            => throw new NotSupportedException($"{transform.GetType().Name} moves pixels without telling where to. Combine single transforms with OneOf instead."),
        _ => this with { Image = transform.Apply(Image, random) }
    };

    /// <summary>Applies one mapping to everything.</summary>
    /// <param name="geometry">Where each new pixel comes from.</param>
    /// <returns>The changed image.</returns>
    public AnnotatedImage Apply(Geometry geometry) {
        AnnotatedImage result = this with { Image = geometry.Apply(Image), Mask = Mask is null ? null : geometry.ApplyToMask(Mask) };
        if (Boxes is null) {
            return result;
        }
        (Tensor boxes, int[] kept) = geometry.ApplyToBoxes(Boxes);
        return result with {
            Boxes = boxes, Labels = Labels is null ? null : Array.ConvertAll(kept, row => Labels[row]),
            Mask = result.Mask is Tensor mask && IsMaskOfBoxes ? Renumber(mask, number => Array.IndexOf(kept, number - 1) + 1) : result.Mask
        };
    }

    static Tensor Renumber(Tensor mask, Func<int, int> change) => Tensor.FromArray(Array.ConvertAll(mask.ToArray(), number => number > 0 ? (float) change((int) number) : 0), mask.Shape);

    /// <summary>Joins four images around a random point, each shrunk to fit its corner.</summary>
    /// <param name="images">Exactly four images with the same channels.</param>
    /// <param name="height">Height of the result.</param>
    /// <param name="width">Width of the result.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The joined image with all boxes. It has a mask only if all four have one.</returns>
    public static AnnotatedImage Mosaic(AnnotatedImage[] images, int height, int width, Random random) {
        if (images.Length is not 4) {
            throw new ArgumentException("A mosaic needs four images.", nameof(images));
        }
        int splitY = random.Next(height / 4, height * 3 / 4 + 1), splitX = random.Next(width / 4, width * 3 / 4 + 1);
        AnnotatedImage[] parts = new AnnotatedImage[4];
        List<Tensor> boxes = [];
        for (int part = 0; part < 4; part++) {
            int partHeight = part < 2 ? splitY : height - splitY, partWidth = part % 2 is 0 ? splitX : width - splitX;
            Tensor image = images[part].Image;
            parts[part] = images[part].Apply(Geometry.Rectangle(0, 0, image.Size(2), image.Size(1), partHeight, partWidth));
            if (parts[part].Boxes is Tensor own) {
                int left = part % 2 is 0 ? 0 : splitX, top = part < 2 ? 0 : splitY;
                int before = boxes.Sum(box => box.Size(0));
                if (parts[part] is { IsMaskOfBoxes: true, Mask: Tensor mask }) {
                    parts[part] = parts[part] with { Mask = Renumber(mask, number => number + before) };
                }
                boxes.Add(own + Tensor.FromArray([left, top, left, top], 4));
            }
        }
        Tensor Join(Func<AnnotatedImage, Tensor> choose) => Tensor.Cat(-2, Tensor.Cat(-1, choose(parts[0]), choose(parts[1])), Tensor.Cat(-1, choose(parts[2]), choose(parts[3])));
        return new AnnotatedImage(Join(part => part.Image), boxes.Count is 0 ? null : Tensor.Cat(0, [.. boxes]),
                                  parts.Any(part => part.Labels is null) ? null : [.. parts.SelectMany(part => part.Labels!)],
                                  parts.Any(part => part.Mask is null) ? null : Join(part => part.Mask!)) { IsMaskOfBoxes = parts.All(part => part.IsMaskOfBoxes) };
    }

    private AnnotatedImage Bend(ElasticDeform elastic, Random random) {
        if (Boxes is not null) {
            throw new NotSupportedException("Elastic deformation cannot move boxes.");
        }
        Tensor field = elastic.DrawField(Image.Size(1), Image.Size(2), random);
        return this with {
            Image = ImageTransforms.Displace(Image, field, nearest: false),
            Mask = Mask is null ? null : ImageTransforms.Displace(Mask.Unsqueeze(0), field, nearest: true).Squeeze(0)
        };
    }
}
