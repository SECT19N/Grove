using System.Buffers.Binary;

namespace Grove.Data.Tests;

/// <summary>A folder that is deleted after the test.</summary>
sealed class TemporaryFolder : IDisposable {
    /// <summary>Where it is.</summary>
    public string Path { get; } = Directory.CreateTempSubdirectory("grove").FullName;

    /// <summary>Path of a file inside.</summary>
    public string File(string name) => System.IO.Path.Combine(Path, name);

    /// <inheritdoc/>
    public void Dispose() => Directory.Delete(Path, recursive: true);
}

/// <summary>Tests for datasets, samplers and the loader.</summary>
public class LoaderTests {
    static TensorDataset Numbers(int count) => new(Tensor.Arange(count).Unsqueeze(1), Tensor.Arange(count));

    static float[][] Run(DataLoader loader) => [.. loader.Select(batch => batch.Input.ToArray())];

    /// <summary>Batches come in order, and the last one may be short.</summary>
    [Fact]
    public void BatchesInOrder() {
        DataLoader loader = new(Numbers(5), 2);
        Assert.Equal(3, loader.BatchCount);
        Assert.Equal([[0, 1], [2, 3], [4]], Run(loader));
        Assert.Equal(2, Run(new DataLoader(Numbers(5), 2, dropLast: true)).Length);
        Assert.Equal([2, 1], loader.First().Input.Shape);
        Assert.Equal([2], loader.First().Target.Shape);
    }

    /// <summary>The number of workers does not change any random choice.</summary>
    [Fact]
    public void WorkersDoNotChangeResults() {
        DataLoader Create(int workers) => new(Numbers(50), 4, shuffle: true, transform: new RandomNoise(1).OnInput(), workers: workers, seed: 7);
        DataLoader alone = Create(0), many = Create(8);
        float[][] first = Run(alone);
        Assert.Equal(first, Run(many));
        float[][] second = Run(alone);
        Assert.NotEqual(first, second);
        Assert.Equal(second, Run(many));
        Assert.Equal(second, Run(new DataLoader(Numbers(50), 4, shuffle: true, transform: new RandomNoise(1).OnInput(), seed: 7) { Epoch = 1 }));
    }

    /// <summary>Errors in the background reach the caller, and leaving early is fine.</summary>
    [Fact]
    public void WorkerErrorsAreReported() {
        MapDataset<Sample, Sample> broken = new(Numbers(9), sample => sample.Target.Item() is 6 ? throw new InvalidDataException("bad item") : sample);
        Assert.Throws<InvalidDataException>(() => Run(new DataLoader(broken, 2, workers: 3)));
        Assert.Equal([0, 1], new DataLoader(broken, 2, workers: 3).First().Input.ToArray());
    }

    /// <summary>Samples of different length are filled up.</summary>
    [Fact]
    public void PaddingCollate() {
        ListDataset<Sample> words = new([new(Tensor.Ones(3), Tensor.Ones(3)), new(Tensor.Ones(1), Tensor.Ones(1))]);
        Sample batch = new DataLoader(words, 2, collate: Collate.Pad(inputValue: 9)).Single();
        Check.Close([2, 3], [1, 1, 1, 1, 9, 9], batch.Input);
        Check.Close([2, 3], [1, 1, 1, 1, -100, -100], batch.Target);
    }

    /// <summary>Splits do not overlap and cover everything.</summary>
    [Fact]
    public void Splits() {
        TensorDataset numbers = Numbers(10);
        Subset<Sample>[] parts = DatasetSplit.Random(numbers, new Random(1), 0.8, 0.2);
        Assert.Equal([8, 2], parts.Select(part => part.Count));
        Assert.Equal(10, parts.SelectMany(Targets).Distinct().Count());
        (Subset<Sample> Training, Subset<Sample> Validation)[] folds = [.. DatasetSplit.KFold(numbers, 3, new Random(1))];
        Assert.Equal(10, folds.SelectMany(fold => Targets(fold.Validation)).Distinct().Count());
        Assert.All(folds, fold => Assert.Empty(Targets(fold.Training).Intersect(Targets(fold.Validation))));
        Assert.Equal(12, new ConcatDataset<Sample>(numbers, Numbers(5))[2 + 10].Target.Item() + 10);
    }

    static IEnumerable<float> Targets(IDataset<Sample> data) => Enumerable.Range(0, data.Count).Select(i => data[i].Target.Item());

    /// <summary>Weighted draws balance classes, strata stay mixed, and buckets hold similar lengths.</summary>
    [Fact]
    public void Samplers() {
        int[] labels = [.. Enumerable.Repeat(0, 90), .. Enumerable.Repeat(1, 10)];
        int[] drawn = new WeightedSampler(WeightedSampler.BalanceClasses(labels), 10_000).Order(new Random(1));
        Check.Close(0.5, drawn.Average(index => labels[index]), 0.03);
        int[] mixed = new StratifiedSampler(labels).Order(new Random(1));
        Assert.Equal(100, mixed.Distinct().Count());
        Assert.All(mixed.Chunk(20), part => Assert.InRange(part.Sum(index => labels[index]), 1, 3));
        int[] lengths = [.. Enumerable.Range(0, 41).Select(i => i * 7 % 41)];
        int[] buckets = new LengthBucketSampler(lengths, 4).Order(new Random(1));
        Assert.Equal(41, buckets.Distinct().Count());
        Assert.All(buckets.Chunk(4), batch => Assert.True(batch.Max(index => lengths[index]) - batch.Min(index => lengths[index]) < 4));
    }
}

/// <summary>Tests for file formats.</summary>
public class FileTests {
    /// <summary>PNG files survive writing and reading, also when another program wrote them.</summary>
    /// <param name="channels">Number of channels.</param>
    [Theory]
    [InlineData(1)] [InlineData(3)] [InlineData(4)]
    public void PngRoundTrip(int channels) {
        Tensor image = (Tensor.Rand(channels, 5, 7) * 255f).Round() / 255f;
        Check.Close([channels, 5, 7], image.ToArray(), ImageFile.Decode(ImageFile.EncodePng(image)));
    }

    /// <summary>A 4 by 2 palette PNG with 2 bits per pixel, and a 2 by 2 color PNG that uses the Paeth and average filters. Both written by Python's zlib.</summary>
    /// <param name="file">File contents.</param>
    /// <param name="shape">Expected shape.</param>
    /// <param name="expected">Expected values times 255.</param>
    [Theory]
    [MemberData(nameof(ForeignPngs))]
    public void PngFromOtherPrograms(string file, int[] shape, float[] expected)
        => Check.Close(shape, expected, ImageFile.Decode(Convert.FromBase64String(file)) * 255f, 1e-2);

    /// <summary>Files made outside this library.</summary>
    public static TheoryData<string, int[], float[]> ForeignPngs => new() {
        { "iVBORw0KGgoAAAANSUhEUgAAAAQAAAACAgMAAAACxpXwAAAADFBMVEX/AAAA/wAAAP8KFB4iiCkEAAAADElEQVR4nGOQZngCAAE5AQBFZJGbAAAAAElFTkSuQmCC", [3, 2, 4], [255, 0, 0, 10, 10, 0, 0, 255, 0, 255, 0, 20, 20, 0, 255, 0, 0, 0, 255, 30, 30, 255, 0, 0] },
        { "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGPhEpGTk5NjdnTz1tXVBQALXwH3V3n56wAAAABJRU5ErkJggg==", [3, 2, 2], [10, 40, 70, 100, 20, 50, 80, 110, 30, 60, 90, 120] },
        // Interlaced, with all five filters. Pillow reads the same values.
        { "iVBORw0KGgoAAAANSUhEUgAAAAkAAAAGCAIAAAHpohMEAAAAuUlEQVR42gGuAFH/AHlCvfLG2gHLTXYCHqru6ZijDUOeA/CEd6gP2gQKh6iAsnIAIPb30k0KPBYXeBKeEGXQAfIhBnDP7evXFE1IggI7jxw06uF04odpGK4Dnlx9ZfbP9QfXa1HrBMrjRPFOzorMXT/iK1PmGfmx+T4Zp5mmGeFc0wCVhk8VraC4RsHA68U0itx5mt+Em60F1KEKwEQBcYl6NtZkitXGeT48rLbMGb7eBFeH7mRMLQ3OlPRVs3F+EzsAAAAASUVORK5CYII=", [3, 6, 9], [121, 242, 240, 98, 203, 77, 32, 154, 242, 202, 187, 69, 132, 215, 208, 14, 167, 136, 32, 45, 210, 150, 60, 193, 120, 3, 16, 149, 21, 184, 192, 52, 121, 132, 5, 10, 30, 180, 250, 10, 233, 90, 160, 153, 13, 113, 167, 49, 170, 86, 111, 115, 97, 142, 66, 33, 132, 240, 77, 199, 81, 15, 198, 227, 49, 253, 223, 197, 118, 143, 53, 145, 246, 176, 77, 218, 22, 169, 18, 39, 101, 134, 173, 70, 235, 138, 154, 155, 212, 192, 170, 180, 11, 189, 152, 186, 189, 193, 67, 137, 95, 52, 114, 40, 230, 61, 161, 174, 189, 6, 119, 243, 118, 7, 21, 137, 218, 68, 18, 111, 154, 179, 172, 83, 108, 63, 247, 34, 10, 212, 23, 142, 158, 55, 208, 79, 160, 193, 197, 220, 223, 173, 161, 68, 238, 142, 31, 128, 163, 94, 135, 53, 158, 122, 222, 164, 224, 172, 138, 17, 93, 43] }
    };

    /// <summary>BMP rows run from bottom to top, and colors are stored blue first.</summary>
    [Fact]
    public void Bmp() {
        byte[] file = new byte[54 + 16];
        "BM"u8.CopyTo(file);
        foreach ((int offset, int value) in new[] { (10, 54), (14, 40), (18, 2), (22, 2), (26, 1 | 24 << 16) }) {
            BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(offset), value);
        }
        file[54 + 8] = 255;                    // blue of the top left pixel
        file[54 + 5] = 255;                    // red of the bottom right pixel
        Check.Close([3, 2, 2], [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0], ImageFile.Decode(file));
    }

    /// <summary>Damaged and unknown files give a clear error.</summary>
    [Fact]
    public void BadImagesThrow() {
        byte[] png = ImageFile.EncodePng(Tensor.Rand(3, 4, 4));
        Assert.Throws<InvalidDataException>(() => ImageFile.Decode(png[..^20]));
        png[45] ^= 1;
        Assert.Throws<InvalidDataException>(() => ImageFile.Decode(png));
        Assert.Throws<InvalidDataException>(() => ImageFile.Decode([0xFF, 0xD8, 0xFF]));
        Assert.Throws<InvalidDataException>(() => ImageFile.Decode([1, 2, 3]));
    }

    /// <summary>Class folders become labels.</summary>
    [Fact]
    public void ImageFolders() {
        using TemporaryFolder folder = new();
        foreach (string name in (string[]) ["dog", "cat"]) {
            Directory.CreateDirectory(folder.File(name));
            ImageFile.WritePng(folder.File($"{name}/1.png"), Tensor.Full(name is "dog" ? 1 : 0, 1, 2, 2));
        }
        ImageFolder images = new(folder.Path);
        Assert.Equal(["cat", "dog"], images.Classes);
        Assert.Equal(1, images[1].Target.Item());
        Check.Close([3, 2, 2], Tensor.Ones(12).ToArray(), images[1].Input);
    }

    /// <summary>Quotes, line breaks, blank lines and missing numbers.</summary>
    [Fact]
    public void Csv() {
        CsvTable table = CsvTable.Read(new StringReader("name,size,\"a \"\"b\"\"\"\r\n\"x, y\",1.5,3\r\n\r\n\"two\nlines\",,4"));
        Assert.Equal(["name", "size", "a \"b\""], table.Columns);
        Assert.Equal(["x, y", "two\nlines"], table.Column("name"));
        float[] numbers = table.ToTensor("a \"b\"", "size").ToArray();
        Assert.Equal([3, 1.5f, 4, float.NaN], numbers);
        Assert.Throws<InvalidDataException>(() => table.ToTensor("name"));
        Assert.Throws<ArgumentException>(() => table.Column("missing"));
        Assert.Throws<InvalidDataException>(() => CsvTable.Read(new StringReader("a,b\n1")));
    }

    sealed record Item(string Text, int Label);

    /// <summary>One JSON object per line. Errors name the line.</summary>
    [Fact]
    public void JsonLines() {
        using TemporaryFolder folder = new();
        File.WriteAllText(folder.File("a.jsonl"), "{\"text\":\"hi\",\"label\":2}\n\n{\"text\":\"yo\",\"label\":3}");
        Assert.Equal(new Item("yo", 3), LineFiles.ReadJson<Item>(folder.File("a.jsonl"))[1]);
        File.WriteAllText(folder.File("b.jsonl"), "{}\n{oops");
        Assert.Contains("line 2", Assert.Throws<InvalidDataException>(() => LineFiles.ReadJson<Item>(folder.File("b.jsonl"))).Message);
    }

    /// <summary>WAV files survive writing and reading.</summary>
    [Fact]
    public void Wav() {
        using TemporaryFolder folder = new();
        WavFile.Write(folder.File("a.wav"), [0, 0.5f, -1, 2], 8000);
        (float[] samples, int rate) = WavFile.ReadMono(folder.File("a.wav"));
        Assert.Equal(8000, rate);
        Check.Close([0, 0.5f, -1, 1], samples, 1e-3);
        File.WriteAllText(folder.File("b.wav"), "not audio");
        Assert.Throws<InvalidDataException>(() => WavFile.Read(folder.File("b.wav")));
    }

    /// <summary>The MNIST format, and the refusal to use the network without being asked.</summary>
    [Fact]
    public void BuiltInSets() {
        (byte[] values, int[] shape) = BuiltInDatasets.ParseIdx([0, 0, 8, 2, 0, 0, 0, 1, 0, 0, 0, 2, 7, 9]);
        Assert.Equal([1, 2], shape);
        Assert.Equal([7, 9], values);
        using TemporaryFolder folder = new();
        Assert.Throws<FileNotFoundException>(() => BuiltInDatasets.Mnist(folder.Path, training: true));
        LabelledImages images = new([0, 255, 51, 0], [3, 1], ["a", "b", "c", "d"], 1, 1, 2);
        Check.Close([1, 1, 2], [0.2f, 0], images[1].Input);
        Assert.Equal(1, images[1].Target.Item());
    }
}

/// <summary>Tests for tables and synthetic data.</summary>
public class TableTests {
    /// <summary>Scaling can be undone, and constant columns stay finite.</summary>
    [Fact]
    public void Scalers() {
        Tensor table = Check.Of([1, 5, 3, 5, 5, 5], 3, 2);
        ColumnScaler standard = ColumnScaler.Standard(table);
        Check.Close([0, 0], standard.Apply(table).Mean(0));
        Check.Close(table.ToArray(), standard.Undo(standard.Apply(table)));
        Check.Close([0, 0, 0.5f, 0, 1, 0], ColumnScaler.MinMax(table).Apply(table));
    }

    /// <summary>Missing values are filled with the mean or median of the rest.</summary>
    [Fact]
    public void MissingValues() {
        Tensor table = Check.Of([1, float.NaN, 2, 4, 6, 8], 3, 2);
        Check.Close([3, 6], Tables.MeanWithoutMissing(table));
        Check.Close([2, 6], Tables.MedianWithoutMissing(table));
        Check.Close([1, 6, 2, 4, 6, 8], Tables.FillMissing(table, Tables.MeanWithoutMissing(table)));
    }

    /// <summary>Known and unknown categories.</summary>
    [Fact]
    public void Categories() {
        CategoryEncoder encoder = new(["red", "blue", "red"]);
        Check.Close([1, 0], encoder.ToIds(["red", "blue"]));
        Check.Close([2, 2], [0, 1, 0, 0], encoder.ToOneHot(["red", "green"]));
        Assert.Throws<ArgumentException>(() => encoder.ToIds(["green"]));
    }

    /// <summary>Windows over a series.</summary>
    [Fact]
    public void Windows() {
        TensorDataset pairs = Tables.Windows(Tensor.Arange(6).Unsqueeze(1), inputLength: 3, targetLength: 1);
        Assert.Equal(3, pairs.Count);
        Check.Close([1, 2, 3], pairs[1].Input);
        Check.Close([4], pairs[1].Target);
    }

    /// <summary>New samples of a rare class lie between existing ones.</summary>
    [Fact]
    public void Smote() {
        Tensor made = Tables.Smote(Check.Of([0, 0, 1, 1, 9, 9], 3, 2), 50, new Random(1), neighbors: 1);
        Assert.Equal([50, 2], made.Shape);
        Check.Close(made.Slice(1, 0, 1).ToArray(), made.Slice(1, 1, 2));             // all points lie on the diagonal
    }

    /// <summary>Shapes and classes of made-up data.</summary>
    [Fact]
    public void Synthetic() {
        Random random = new(1);
        Assert.Equal([600, 2], SyntheticData.Spirals(random).Inputs.Shape);
        Assert.Equal(2, SyntheticData.Moons(random).Targets.ToArray().Distinct().Count());
        Assert.Equal(300, SyntheticData.Blobs(random).Count);
        TensorDataset line = SyntheticData.LinearRegression(random, 5, [2, -1], bias: 3, noise: 0);
        Sample one = line[0];
        Check.Close(2 * one.Input.ToArray()[0] - one.Input.ToArray()[1] + 3, one.Target.Item());
        TensorDataset waves = SyntheticData.SineWaves(random, 2, 10);
        Check.Close(waves.Inputs.Slice(1, 1, 10).ToArray(), waves.Targets.Slice(1, 0, 9));
    }
}

/// <summary>Tests for image augmentation.</summary>
public class AugmentationTests {
    static readonly Tensor Image = Tensor.Arange(12).Reshape(1, 3, 4) / 12f;
    static readonly Tensor Color = Check.Of([1, 0.2f, 0, 0.2f, 0, 0.2f], 3, 1, 2);

    static Tensor Run(ITransform transform, Tensor image, int seed = 1) => transform.Apply(image, new Random(seed));

    /// <summary>Flips, crops and borders copy pixels exactly.</summary>
    [Fact]
    public void ExactMoves() {
        Check.Close(Image.Flip(2).ToArray(), Run(new RandomHorizontalFlip(1), Image));
        Check.Close(Image.Flip(1).ToArray(), Run(new RandomVerticalFlip(1), Image));
        Check.Close(Image.Slice(1, 0, 2).Slice(2, 1, 3).ToArray(), Run(new CenterCrop(2, 2), Image));
        Assert.Equal([3, 10, 20], ((ITransform) new ResizeShortSide(10)).Apply(Tensor.Zeros(3, 30, 60), new Random(1)).Shape);
        Assert.Equal([3, 15, 10], ((ITransform) new ResizeShortSide(10)).Apply(Tensor.Zeros(3, 6, 4), new Random(1)).Shape);
        Assert.Equal([3, 6, 4], ((ITransform) new ResizeShortSide(10, OnlyShrink: true)).Apply(Tensor.Zeros(3, 6, 4), new Random(1)).Shape);
        Check.Close(Image.Pad(1, 1, 1).Pad(2, 1, 1).ToArray(), Run(new AddBorder(1), Image));
        Check.Close(Image.ToArray(), Run(new Resize(3, 4), Image));
        Check.Close(Image.ToArray(), Geometry.Affine(3, 4).Apply(Image));
        Assert.Equal([1, 5, 6], Run(new RandomCrop(5, 6, Border: 2), Image).Shape);
        Assert.Equal([1, 8, 9], Run(new RandomResizedCrop(8, 9), Image).Shape);
    }

    /// <summary>Resizing keeps the mean and does not darken the edges.</summary>
    [Fact]
    public void ResizeKeepsBrightness() {
        Check.Close(Tensor.Ones(99).ToArray(), Run(new Resize(9, 11), Tensor.Ones(1, 4, 4)));
        Tensor stripes = Tensor.Arange(16).Unsqueeze(0).Tile(16, 1).Unsqueeze(0) * 0.5f;
        stripes = stripes - stripes.Floor();                                  // columns alternate between 0 and 0.5
        Assert.All(Run(new Resize(4, 4), stripes).ToArray(), value => Assert.InRange(value, 0.2f, 0.3f));
    }

    /// <summary>A quarter turn moves the top right corner to the top left. A perspective with unmoved corners changes nothing.</summary>
    [Fact]
    public void Turns() {
        Tensor square = Tensor.Arange(9).Reshape(1, 3, 3);
        Check.Close([2, 5, 8, 1, 4, 7, 0, 3, 6], Geometry.Affine(3, 3, degrees: 90).Apply(square), 1e-3);
        Check.Close(square.ToArray(), Geometry.Perspective(3, 3, [0, 0, 3, 0, 3, 3, 0, 3]).Apply(square), 1e-3);
        Assert.Equal([1, 3, 3], Run(new RandomPerspective(Probability: 1), square).Shape);
    }

    /// <summary>Boxes and masks follow the image.</summary>
    [Fact]
    public void AnnotationsFollow() {
        Tensor mask = Tensor.Zeros(8, 8).MaskedFill(BatchMixing.Inside(8, 1, 3).Unsqueeze(1) * BatchMixing.Inside(8, 2, 6), 1);
        AnnotatedImage marked = new(mask.Unsqueeze(0), Check.Of([2, 1, 6, 3, 7, 7, 8, 8], 2, 4), [5, 6], mask);
        Compose pipeline = new(new RandomHorizontalFlip(1), new RandomVerticalFlip(1), new Resize(16, 16), new ColorJitter(Brightness: 0.1f));
        AnnotatedImage result = marked.Apply(pipeline, new Random(1));
        Check.Close([4, 10, 12, 14, 0, 0, 2, 2], result.Boxes!);
        Check.Close(4 * 8, result.Mask!.Sum().Item());
        AnnotatedImage cropped = marked.Apply(Geometry.Rectangle(0, 0, 4, 4, 4, 4));
        Assert.Equal([5], cropped.Labels!);
        Check.Close([2, 1, 4, 3], cropped.Boxes!);
        AnnotatedImage turned = marked.Apply(Geometry.Affine(8, 8, degrees: 90));
        Check.Close([1, 2, 3, 6], turned.Boxes!.Slice(0, 0, 1), 1e-3);
        Check.Close(turned.Image.ToArray(), turned.Mask!, 1e-3);
        Assert.Throws<NotSupportedException>(() => marked.Apply(new RandAugment(), new Random(1)));
        AnnotatedImage mosaic = AnnotatedImage.Mosaic([marked, marked, marked, marked], 20, 20, new Random(1));
        Assert.Equal([1, 20, 20], mosaic.Image.Shape);
        Assert.Equal(8, mosaic.Boxes!.Size(0));
    }

    /// <summary>Colors.</summary>
    [Fact]
    public void Colors() {
        Check.Close(Color.ToArray(), ImageTransforms.Hue(Color, 0), 1e-4);
        Check.Close([0, 0.2f, 1, 0.2f, 0, 0.2f], ImageTransforms.Hue(Color, 1f / 3), 1e-4);    // red turns green, gray stays
        Check.Close([0, 0.2f, 0, 0.2f, 1, 0.2f], ImageTransforms.Hue(Color, -1f / 3), 1e-4);
        Check.Close([0.299f, 0.2f], ImageTransforms.Grayscale(Color));
        Check.Close(Color.ToArray(), ImageTransforms.Saturation(Color, 1));
        Check.Close([0, 0.5f, 1], ImageTransforms.Equalize(Check.Of([0.4f, 0.5f, 0.6f], 1, 1, 3)));
        Check.Close([0.2f, 0.3f], ImageTransforms.Solarize(Check.Of([0.2f, 0.7f], 1, 1, 2), 0.5f));
        Assert.Equal(2, ImageTransforms.Posterize(Tensor.Rand(1, 9, 9), 1).ToArray().Distinct().Count());
        Check.Close(Tensor.Ones(12).ToArray(), ImageTransforms.Blur(Tensor.Ones(1, 3, 4), 2));
    }

    /// <summary>Every random transform keeps the shape and repeats with the same seed.</summary>
    [Fact]
    public void RandomTransforms() {
        Tensor image = Tensor.Rand(3, 12, 10);
        ITransform[] transforms = [new RandomAffine(20, 0.1f, 0.2f, 10), new RandomPerspective(Probability: 1), new ElasticDeform(), new ColorJitter(0.4f, 0.4f, 0.4f, 0.1f), new RandomGrayscale(1),
            new RandomBlur(), new RandomNoise(), new Cutout(4), new RandomErasing(1), new RandAugment(20, 1), new TrivialAugment(), new OneOf(new Cutout(3), new RandomNoise()), new RandomApply(new Cutout(3), 0.5f)];
        foreach (ITransform transform in transforms) {
            Tensor result = Run(transform, image);
            Assert.Equal(image.Shape, result.Shape);
            Assert.All(result.ToArray(), value => Assert.True(float.IsFinite(value)));
            Assert.Equal(result.ToArray(), Run(transform, image).ToArray());
        }
        Assert.Contains(0f, Run(new Cutout(4), image).ToArray());
        Check.Close([1, -1], Run(new Normalize([2, 2], [1, 1]), Check.Of([3, 1], 2, 1, 1)));
    }

    /// <summary>Mixed labels add up to 1 and match the mixed pixels.</summary>
    [Fact]
    public void BatchMixers() {
        // Every pixel holds the class of its image, so the mean pixel must match the mean class.
        Tensor classes = Tensor.Arange(4), images = classes.Reshape(4, 1, 1, 1).Expand(4, 1, 8, 8);
        foreach (Func<Sample, Random, Sample> mix in (Func<Sample, Random, Sample>[]) [new MixUp(4, 1).Apply, new CutMix(4).Apply, new MosaicMix(4).Apply]) {
            for (int seed = 0; seed < 20; seed++) {
                Sample mixed = mix(new Sample(images, classes), new Random(seed));
                Check.Close([1, 1, 1, 1], mixed.Target.Sum(1));
                Check.Close(mixed.Target.MatMul(classes).ToArray(), mixed.Input.Reshape(4, -1).Mean(1));
            }
        }
    }

    /// <summary>With names, images are mixed in their own way, and everything else follows by the same share.</summary>
    [Fact]
    public void BatchMixersHandleNames() {
        Tensor classes = Tensor.Arange(4), images = classes.Reshape(4, 1, 1, 1).Expand(4, 1, 8, 8), numbers = classes.Reshape(4, 1);
        MultiSample batch = new(new Dictionary<string, Tensor> { ["row"] = numbers, ["photo"] = images }, new Dictionary<string, Tensor> { ["kind"] = classes, ["price"] = 2 * numbers, ["other"] = classes });
        Dictionary<string, int> others = new() { ["other"] = 5 };
        foreach (Func<Sample, Random, Sample> mix in (Func<Sample, Random, Sample>[]) [new MixUp(4, 1) { OtherClasses = others }.Apply, new CutMix(4) { OtherClasses = others, Image = "photo" }.Apply, new MosaicMix(4) { OtherClasses = others, Image = "photo" }.Apply]) {
            MultiSample mixed = (MultiSample) mix(batch, new Random(3));
            float[] expected = mixed.Targets["kind"].MatMul(classes).ToArray();
            Assert.NotEqual(classes.ToArray(), expected);
            Check.Close(expected, mixed.Inputs["photo"].Reshape(4, -1).Mean(1));
            Check.Close(expected, mixed.Inputs["row"].Squeeze(1));
            Check.Close(expected, mixed.Targets["price"].Squeeze(1) / 2);
            Assert.Equal([4, 5], mixed.Targets["other"].Shape);
            Assert.Contains("other", Assert.Throws<ArgumentException>(() => new MixUp(4).Apply(batch, new Random(3))).Message);
        }
        Assert.Throws<ArgumentException>(() => new CutMix(4) { Image = "nothing" }.Apply(batch, new Random(1)));
    }

    /// <summary>Tokens.</summary>
    [Fact]
    public void Tokens() {
        Random random = new(1);
        int[] tokens = [.. Enumerable.Range(10, 1000)];
        Check.Close(800, TokenTransforms.Drop(tokens, 0.2f, random).Length, 60);
        Assert.Single(TokenTransforms.Drop([1, 2, 3], 1, random));
        Assert.Equal(tokens, TokenTransforms.SwapNeighbors(tokens, 50, random).Order());
        Sample masked = TokenTransforms.MaskForTraining([.. tokens, .. new int[1000]], maskId: 5, vocabularySize: 2000, random, probability: 0.5f, protectedIds: 0);
        float[] input = masked.Input.ToArray(), target = masked.Target.ToArray();
        Check.Close(500, target.Count(value => value is not -100), 60);
        Check.Close(400, input.Count(value => value is 5), 60);
        Assert.All(target[1000..], value => Assert.Equal(-100, value));
        Assert.All(Enumerable.Range(0, 1000).Where(i => target[i] is -100), i => Assert.Equal(tokens[i], input[i]));
    }
}

/// <summary>Tests for audio augmentation.</summary>
public class AudioAugmentationTests {
    const int Rate = 8000;

    static float[] Tone(double hertz, int length = 8000, int rate = Rate)
        => [.. Enumerable.Range(0, length).Select(i => (float) Math.Sin(2 * Math.PI * hertz * i / rate))];

    /// <summary>Loudest frequency in the middle of the signal.</summary>
    static double Pitch(float[] samples, int rate = Rate) {
        const int Size = 4096;
        float[] middle = samples.AsSpan((samples.Length - Size) / 2, Size).ToArray();
        System.Numerics.Complex[] spectrum = Core.Signal.Stft(middle, Size, Size)[0];
        return (double) Enumerable.Range(0, Size / 2).MaxBy(bin => spectrum[bin].Magnitude) * rate / Size;
    }

    /// <summary>Resampling keeps a tone and removes one that is too high.</summary>
    [Fact]
    public void Resampling() {
        float[] down = AudioTransforms.Resample(Tone(440, 16000, 16000), 16000, 8000);
        Check.Close(Tone(440)[100..7900], down[100..7900], 1e-2);
        Assert.All(AudioTransforms.Resample(Tone(6000, 16000, 16000), 16000, 8000)[100..7900], value => Assert.InRange(value, -0.02f, 0.02f));
    }

    /// <summary>Speed changes the length, pitch changes the frequency.</summary>
    [Fact]
    public void StretchAndShift() {
        float[] slow = AudioTransforms.TimeStretch(Tone(440), 0.5f);
        Check.Close(16000, slow.Length, 300);
        Check.Close(440, Pitch(slow), 5);
        float[] octave = AudioTransforms.PitchShift(Tone(440), 12);
        Assert.Equal(8000, octave.Length);
        Check.Close(880, Pitch(octave), 5);
        Check.Close(Tone(440)[1000..7000], AudioTransforms.TimeStretch(Tone(440), 1)[1000..7000], 1e-2);
    }

    /// <summary>Noise has the wanted loudness.</summary>
    [Fact]
    public void Loudness() {
        float[] tone = Tone(440), noisy = AudioTransforms.AddWhiteNoise(tone, 10, new Random(1));
        double noisePower = tone.Zip(noisy, (a, b) => (double) (a - b) * (a - b)).Average();
        Check.Close(0.05, noisePower, 0.005);
        Check.Close([2, -2], AudioTransforms.Gain([1, -1], 6.0206f));
        Check.Close([0, 1, 2], AudioTransforms.TimeShift([1, 2, 3], 1));
        Check.Close([2, 3, 0], AudioTransforms.TimeShift([1, 2, 3], -1));
    }

    /// <summary>Spectrogram features have the right shape and find the tone.</summary>
    [Fact]
    public void Features() {
        Tensor mel = AudioTransforms.LogMel(Tone(1000), Rate, melCount: 40);
        Assert.Equal([40, 1 + (8000 - 512) / 160], mel.Shape);
        double loudest = mel.Mean(1).Argmax(0).Item();
        Check.Close(1000, Core.Signal.MelToHz(Core.Signal.HzToMel(4000) * (loudest + 1) / 41), 80);
        Assert.Equal([13, mel.Size(1)], AudioTransforms.Mfcc(mel).Shape);
        Tensor hidden = AudioTransforms.SpecAugment(mel, new Random(2));
        Assert.Equal(mel.Shape, hidden.Shape);
        Assert.NotEqual(mel.ToArray(), hidden.ToArray());
    }
}
