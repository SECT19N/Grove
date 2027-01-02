namespace Grove.Examples.Tests;

public class DataExamples : Example {
    static void WritePhotos(string folder, int count, int channels = 3) {
        Directory.CreateDirectory(folder);
        for (int i = 0; i < count; i++) {
            ImageFile.WritePng(Path.Combine(folder, $"{i}.png"), Tensor.Rand(channels, 20, 24));
        }
    }

    [Fact]
    public void Loader() {
        #region DataLoader
        TensorDataset data = new(Tensor.Randn(100, 4), Tensor.Zeros(100));  // 100 samples with 4 numbers each
        DataLoader loader = new(data, batchSize: 32, shuffle: true);

        foreach (Sample batch in loader) {  // 4 batches: 32, 32, 32 and 4 samples
            Console.WriteLine(batch.Input.Size(0));
        }
        #endregion
        Assert.Equal([32, 32, 32, 4], loader.Select(batch => batch.Input.Size(0)));
    }

    [Fact]
    public void InMemory() {
        #region TensorDataset
        Tensor sizes = Tensor.FromArray([50, 80, 120, 200], 4, 1);  // 4 houses with one number each
        Tensor prices = Tensor.FromArray([1.0f, 1.5f, 2.2f, 3.6f], 4, 1);

        TensorDataset houses = new(sizes, prices);
        Sample third = houses[2];  // Input is 120, Target is 2.2
        #endregion
        Check.Close([120], third.Input);
        Check.Close([2.2f], third.Target);
    }

    [Fact]
    public void Mapped() {
        #region MapDataset
        // Any source becomes training data with a function. It runs only when an item is needed.
        ListDataset<string> words = new(["tree", "forest", "oak"]);
        MapDataset<string, Sample> samples = new(words, word => new Sample(Tensor.Full(word.Length, 1), Tensor.Full(word.Contains('o') ? 1 : 0)));

        Sample second = samples[1];  // Input is 6, Target is 1
        #endregion
        Check.Close([6], second.Input);
        Check.Close(1, second.Target.Item());
    }

    [Fact]
    public void Splits() {
        #region DatasetSplit
        TensorDataset data = SyntheticData.Blobs(new Random(1), pointsPerClass: 100, classes: 3);  // 300 points

        Subset<Sample>[] parts = DatasetSplit.Random(data, new Random(1), 0.7, 0.15, 0.15);
        Subset<Sample> training = parts[0], validation = parts[1], test = parts[2];  // 210, 45, 45

        // With little data, train several times and let every sample be validation data once.
        foreach ((Subset<Sample> learn, Subset<Sample> check) in DatasetSplit.KFold(data, 5, new Random(1))) {
            Console.WriteLine($"{learn.Count} and {check.Count}");  // 240 and 60
        }
        #endregion
        Assert.Equal([210, 45, 45], new[] { training.Count, validation.Count, test.Count });
        Assert.All(DatasetSplit.KFold(data, 5, new Random(1)), fold => Assert.Equal((240, 60), (fold.Training.Count, fold.Validation.Count)));
    }

    [Fact]
    public void Folder() {
        WritePhotos("images/cats", 3);
        WritePhotos("images/dogs", 2);
        #region ImageFolder
        // images/cats/0.png, images/dogs/0.png and so on
        ImageFolder images = new("images");

        Console.WriteLine(string.Join(", ", images.Classes));  // cats, dogs
        Sample first = images[0];  // Input is [3, height, width], Target is 0 for cats
        DataLoader loader = new(images, 4, shuffle: true, transform: new Resize(64, 64).OnInput());
        #endregion
        Assert.Equal(["cats", "dogs"], images.Classes);
        Assert.Equal([3, 20, 24], first.Input.Shape);
        Check.Close(0, first.Target.Item());
        Assert.Equal([4, 3, 64, 64], loader.First().Input.Shape);
    }

    [Fact]
    public void OneImage() {
        #region ImageFile
        ImageFile.WritePng("noise.png", Tensor.Rand(3, 48, 64));  // values from 0 to 1

        Tensor color = ImageFile.Read("noise.png");  // [3, 48, 64]
        Tensor gray = ImageFile.Read("noise.png", channels: 1);  // [1, 48, 64]
        Tensor pages = ImageFile.ReadPages("noise.png");  // [1, 3, 48, 64], and more pages for TIFF files that have them
        #endregion
        Assert.Equal([3, 48, 64], color.Shape);
        Assert.Equal([1, 48, 64], gray.Shape);
        Assert.Equal([1, 3, 48, 64], pages.Shape);
    }

    [Fact]
    public void MovingPictures() {
        File.WriteAllBytes("cat.gif", Convert.FromBase64String("R0lGODlhCAAGAIEAAAAAAPp4AAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQACgAAACwAAAAACAAGAAAIFQABCBwoMIBBggAMBkCoEKHDhwMDAgAh+QQBCgACACwAAAEABAADAIEAAAD6eAAAAAAAAAAIDAABCBAQQCBBgwECAgAh+QQBCgACACwBAAEABAADAIEAAAD6eAAAAAAAAAAIDAABCBAQQCBBgwECAgAh+QQBCgACACwCAAEABAADAIEAAAD6eAAAAAAAAAAIDAABCBAQQCBBgwECAgA7"));
        #region Animation
        Animation clip = ImageFile.ReadAnimation("cat.gif", channels: 3);
        Console.WriteLine($"{clip.Total} pictures, the first is shown for {clip.Seconds[0]} seconds");
        Tensor input = clip.Frames.Permute(1, 0, 2, 3).Unsqueeze(0);  // [1, 3, frames, height, width] for Conv3D

        Animation part = ImageFile.ReadAnimation("cat.gif", start: 1, count: 100, every: 2);  // pictures 1, 3, 5, ... and at most 100
        #endregion
        Assert.Equal([1, 3, 4, 6, 8], input.Shape);
        Check.Close(0.1, clip.Seconds[0]);
        Assert.Equal([2, 3, 6, 8], part.Frames.Shape);
    }

    [Fact]
    public void Augment() {
        #region Compose
        ITransform augment = new Compose(
            new RandomResizedCrop(64, 64, SmallestShare: 0.5f),
            new RandomHorizontalFlip(),
            new ColorJitter(0.2f, 0.2f, 0.2f));

        Tensor photo = Tensor.Rand(3, 100, 120);
        Tensor changed = augment.Apply(photo, new Random(1));  // [3, 64, 64], and different every time
        #endregion
        Assert.Equal([3, 64, 64], changed.Shape);
    }

    [Fact]
    public void OwnTransform() {
        #region FunctionTransform
        ITransform invert = new FunctionTransform((image, random) => 1 - image);
        ITransform sometimes = new RandomApply(invert, probability: 0.3f);

        Tensor white = invert.Apply(Tensor.Zeros(1, 8, 8), new Random(1));
        #endregion
        Check.Close(1, white.Min().Item());
        Assert.Equal([1, 8, 8], sometimes.Apply(white, new Random(1)).Shape);
    }

    [Fact]
    public void Masks() {
        WritePhotos("photos", 2);
        Directory.CreateDirectory("masks");
        for (int i = 0; i < 2; i++) {
            ImageFile.WritePng($"masks/{i}_mask.png", Tensor.Ones(1, 20, 24) / 255f);
        }
        #region MaskFolder
        // photos/0.png belongs to masks/0_mask.png. The gray value of a mask pixel is its class.
        MaskFolder photos = new("photos", "masks", maskEnding: "_mask");

        Sample first = photos[0];  // Input is the photo, Target one class per pixel
        DataLoader loader = new(photos, 2, transform: new Resize(32, 32).OnMask());  // resizes both together
        #endregion
        Assert.Equal([20, 24], first.Target.Shape[^2..]);
        Check.Close(1, first.Target.Max().Item());
        Assert.Equal([32, 32], loader.First().Target.Shape[^2..]);
    }

    [Fact]
    public void Boxes() {
        WritePhotos("photos", 2);
        Directory.CreateDirectory("labels");
        File.WriteAllText("labels/0.txt", "1 0.5 0.5 0.5 0.5\n");
        File.WriteAllText("labels/1.txt", "0 0.5 0.5 0.25 0.5\n1 0.25 0.25 0.2 0.2\n");
        #region DetectionDataset
        // labels/0.txt has one line per object: class, center x, center y, width, height, as shares of the photo.
        DetectionDataset photos = DetectionDataset.FromYolo("photos", "labels", ["cat", "dog"]);

        // Photos have different numbers of objects, so the loader needs Collate.Boxes.
        DataLoader loader = new(photos, 2, transform: new Resize(64, 64).OnBoxes(), collate: Collate.Boxes);
        #endregion
        Assert.Equal(2, photos.Count);
        Assert.Equal([2, 3, 64, 64], loader.First().Input.Shape);
    }

    [Fact]
    public void Tables() {
        File.WriteAllText("houses.csv", "size,town,price\n50,Bern,1.0\n80,Basel,1.5\n120,Bern,2.2\n");
        #region CsvTable
        // size,town,price
        // 50,Bern,1.0 ...
        CsvTable houses = CsvTable.Load("houses.csv");

        string[] towns = houses.Column("town");  // Bern, Basel, Bern
        Tensor numbers = houses.ToTensor("size", "price");  // [3, 2]
        #endregion
        Assert.Equal(["Bern", "Basel", "Bern"], towns);
        Check.Close([3, 2], [50, 1, 80, 1.5f, 120, 2.2f], numbers);
    }

    [Fact]
    public void Prepared() {
        #region TablePreparation
        CsvTable people = CsvTable.FromRows(["age", "town", "buys"], [
            ["25", "Bern", "yes"], ["", "Basel", "no"], ["41", "Bern", "yes"], ["33", "Basel", "no"]]);

        TablePreparation preparation = TablePreparation.Fit(people, target: "buys");
        Console.WriteLine(preparation);  // what it decided about each column
        TensorDataset samples = preparation.Samples(people);  // numbers only, and the gap is filled

        string json = preparation.ToJson();  // keep it: new rows need the same preparation
        #endregion
        Assert.Equal(4, samples.Count);
        Assert.Equal(["no", "yes"], preparation.Classes!.Order());
        Check.Close(0, samples.Inputs.IsNan().Sum().Item());
        Assert.Equal(samples.Inputs.ToArray(), TablePreparation.FromJson(json).Inputs(people).ToArray());
    }

    [Fact]
    public void Scaler() {
        #region ColumnScaler
        Tensor training = Tensor.FromArray([1, 100, 2, 200, 3, 300], 3, 2);
        ColumnScaler scaler = ColumnScaler.Standard(training);  // learns mean and spread, from training data only

        Tensor scaled = scaler.Apply(training);  // every column now has mean 0 and spread 1
        Tensor original = scaler.Undo(scaled);
        #endregion
        Check.Close([0, 0], scaled.Mean(0));
        Check.Close(training.ToArray(), original, 1e-3);
    }

    [Fact]
    public void Categories() {
        #region CategoryEncoder
        CategoryEncoder towns = new(["Bern", "Basel", "Bern"]);

        Tensor ids = towns.ToIds(["Basel", "Bern"]);  // one number per town, for an Embedding
        Tensor oneHot = towns.ToOneHot(["Basel", "Bern"]);  // [2, 2]: one column per town, for everything else
        #endregion
        Assert.Equal([2, 2], oneHot.Shape);
        Assert.Equal("Basel", towns.Categories[(int) ids.ToArray()[0]]);
    }

    [Fact]
    public void RareClasses() {
        #region WeightedSampler
        int[] labels = [.. Enumerable.Repeat(0, 950), .. Enumerable.Repeat(1, 50)];  // the second class is rare
        TensorDataset data = new(Tensor.Randn(1000, 4), Tensor.FromArray([.. labels.Select(label => (float) label)], 1000));

        // Draws both classes equally often.
        WeightedSampler sampler = new(WeightedSampler.BalanceClasses(labels));
        DataLoader loader = new(data, 100, sampler: sampler);
        #endregion
        Assert.InRange(loader.Sum(batch => batch.Target.Sum().Item()), 420, 580);
    }

    [Fact]
    public void DifferentLengths() {
        #region Collate
        // Sequences of different lengths cannot be stacked. Pad fills the short ones up.
        ListDataset<Sample> texts = new([
            new Sample(Tensor.Ones(3), Tensor.Zeros(3)),
            new Sample(Tensor.Ones(5), Tensor.Zeros(5))]);

        DataLoader loader = new(texts, 2, collate: Collate.Pad());  // Input is [2, 5]; -100 in the target is skipped by the loss
        #endregion
        Sample batch = loader.First();
        Check.Close([2, 5], [1, 1, 1, 0, 0, 1, 1, 1, 1, 1], batch.Input);
        Check.Close([0, 0, 0, -100, -100, 0, 0, 0, 0, 0], batch.Target);
    }

    [Fact]
    public void BucketedLengths() {
        #region LengthBucketSampler
        ListDataset<Sample> texts = new([.. Enumerable.Range(1, 64).Select(length => new Sample(Tensor.Ones(length), Tensor.Zeros(length)))]);

        LengthBucketSampler sampler = new(Enumerable.Range(1, 64), batchSize: 8);
        DataLoader loader = new(texts, 8, sampler: sampler, collate: Collate.Pad());
        #endregion
        Assert.True(loader.Sum(batch => batch.Input.ToArray().Length) < new DataLoader(texts, 8, shuffle: true, collate: Collate.Pad()).Sum(batch => batch.Input.ToArray().Length));
    }

    [Fact]
    public void Mixing() {
        #region MixUp
        TensorDataset photos = new(Tensor.Rand(64, 3, 32, 32), Tensor.Zeros(64));

        // It works on whole batches, so it goes into batchTransform. Labels become shares, which needs SoftCrossEntropyLoss.
        DataLoader loader = new(photos, 16, shuffle: true, batchTransform: new MixUp(ClassCount: 10).Apply);
        Tensor targets = loader.First().Target;  // [16, 10]
        #endregion
        Assert.Equal([16, 10], targets.Shape);
    }

    [Fact]
    public void Sounds() {
        #region LogMel
        float[] tone = [.. Enumerable.Range(0, 16000).Select(i => MathF.Sin(2 * MathF.PI * 440 * i / 16000))];  // one second
        WavFile.Write("tone.wav", tone, 16000);

        (float[] samples, int rate) = AudioFile.ReadMono("tone.wav");
        Tensor picture = new LogMel(rate).Apply(Tensor.FromArray(samples, samples.Length), new Random(1));  // 40 pitches over time
        #endregion
        Assert.Equal(16000, rate);
        Assert.Contains(40, picture.Shape);
    }

    [Fact]
    public void SoundFolder() {
        foreach (string word in new[] { "yes", "no" }) {
            Directory.CreateDirectory($"sounds/{word}");
            WavFile.Write($"sounds/{word}/1.wav", new float[8000], 16000);
        }
        #region AudioFolder
        // sounds/yes/1.wav, sounds/no/1.wav and so on. All are brought to one rate and length.
        AudioFolder sounds = new("sounds", sampleRate: 16000, seconds: 1);
        DataLoader loader = new(sounds, 2, transform: new LogMel(16000).OnInput());  // pictures for Networks.AudioCnn
        #endregion
        Assert.Equal(["no", "yes"], sounds.Classes);
        Assert.Equal(16000, sounds[0].Input.Size(-1));
        Assert.Equal(2, loader.First().Input.Size(0));
    }

    [Fact]
    public void LargeFiles() {
        File.WriteAllText("large.csv", "size,age,price\n50,10,1.0\n80,5,1.5\n120,2,2.2\n");
        #region CsvFile
        using CsvFile file = new("large.csv");  // rows are read only when they are needed
        IDataset<Sample> rows = file.ToSamples(["size", "age"], "price");
        DataLoader loader = new(rows, 2, shuffle: true);
        #endregion
        Assert.Equal(3, rows.Count);
        Assert.Equal([2, 2], loader.First().Input.Shape);
    }

    [Fact]
    public void LargeTexts() {
        #region TextFile
        File.WriteAllLines("lines.txt", ["first", "second", "third"]);

        using TextFile lines = new("lines.txt");
        string second = lines[1];  // "second", without reading the rest into memory
        #endregion
        Assert.Equal("second", second);
        Assert.Equal(3, lines.Count);
    }

    [Fact]
    public void CountObjects() {
        #region ObjectNumbers
        // Two objects, 1 and 2, that touch each other.
        Tensor numbers = Tensor.FromArray([1, 1, 1, 2, 2, 2,
                                           1, 1, 1, 2, 2, 2], 2, 6);
        Tensor classes = ObjectNumbers.WithBorders(numbers);  // 1 1 2 2 1 1: train a U-Net with these three classes

        // After training, number the areas in its answer. Without the border, they no longer touch.
        Tensor areas = ObjectNumbers.Separate(classes);  // 1 1 0 0 2 2
        int count = (int) areas.Max().Item();  // 2
        #endregion
        Assert.Equal(2, count);
        Assert.Equal([1, 1, 0, 0, 2, 2], areas.ToArray()[..6]);
    }

    [Fact]
    public void PreparedOnce() {
        WritePhotos("images/cats", 3);
        #region PackedDataset
        ImageFolder photos = new("images");

        // The first run shrinks every photo and writes one file. Later runs only open it.
        using PackedDataset packed = PackedDataset.Create("images.pack", photos, new Resize(32, 32).OnInput(), compact: true);
        Tensor photo = packed[0].Input;  // [3, 32, 32]
        #endregion
        Assert.True(packed.WasWritten);
        Assert.Equal([3, 32, 32], photo.Shape);
    }

    // Needs the network, so it is compiled but not run.
    static void Known() {
        #region BuiltInDatasets
        LabelledImages training = BuiltInDatasets.Mnist("data", training: true, download: true);  // 12 MB, only once
        LabelledImages test = BuiltInDatasets.Mnist("data", training: false, download: true);

        Module model = Networks.LeNet(10);
        model.Fit(training, new CrossEntropyLoss(), epochs: 3, validation: test, metrics: [new Accuracy()]);
        #endregion
    }
}
