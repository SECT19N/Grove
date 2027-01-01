namespace Grove.Data.Tests;

/// <summary>Tests for photos with boxes.</summary>
public sealed class DetectionTests : IDisposable {
    private readonly TemporaryFolder folder = new();

    /// <inheritdoc/>
    public void Dispose() => folder.Dispose();

    private string At(string name) {
        string path = folder.File(name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        return path;
    }

    private void Photos(params string[] names) {
        foreach (string name in names) {
            ImageFile.WritePng(At($"photos/{name}.png"), Tensor.Rand(3, 10, 20));
        }
    }

    /// <summary>Lines of YOLO become pixels, and mistakes are named with their line.</summary>
    [Fact]
    public void ReadsYolo() {
        Photos("a", "deep/b", "c");
        File.WriteAllText(At("labels/a.txt"), "1 0.5 0.5 0.5 0.4\n\n0 0.0 0.5 0.2 1\n");
        File.WriteAllText(At("labels/deep/b.txt"), "");
        DetectionDataset data = DetectionDataset.FromYolo(folder.File("photos"), folder.File("labels"), ["cat", "dog"]);
        Assert.Equal(3, data.Count);
        Assert.Equal([2, 5], data[0].Target.Shape);
        Check.Close([1, 5, 3, 15, 7, 0, 0, 0, 2, 10], data[0].Target.ToArray(), 1e-5);
        Assert.Equal([0, 5], data[1].Target.Shape);
        Assert.Equal([0, 5], data[2].Target.Shape);
        string version = data.Version;
        File.WriteAllText(At("labels/a.txt"), "2 0.5 0.5 0.5 0.4");
        Assert.Contains("line 1", Assert.Throws<InvalidDataException>(() => DetectionDataset.FromYolo(folder.File("photos"), folder.File("labels"), ["cat", "dog"])).Message);
        Assert.NotEqual(version, DetectionDataset.FromYolo(folder.File("photos"), folder.File("labels"), ["cat", "dog", "cow"]).Version);
    }

    /// <summary>COCO files may have gaps in their numbers, crowds, and photos without objects.</summary>
    [Fact]
    public void ReadsCoco() {
        Photos("a", "b");
        File.WriteAllText(At("coco.json"), """
            {"images": [{"id": 7, "file_name": "b.png"}, {"id": 9, "file_name": "a.png"}],
             "categories": [{"id": 90, "name": "dog"}, {"id": 3, "name": "cat"}],
             "annotations": [{"image_id": 7, "category_id": 90, "bbox": [1, 2, 3.5, 4], "iscrowd": 0}, {"image_id": 7, "category_id": 3, "bbox": [15, 0, 9, 5]},
                             {"image_id": 7, "category_id": 3, "bbox": [0, 0, 1, 1], "iscrowd": 1}]}
            """);
        DetectionDataset data = DetectionDataset.FromCoco(folder.File("photos"), At("coco.json"));
        Assert.Equal(["cat", "dog"], data.Classes);
        Assert.Equal([1, 1, 2, 4.5f, 6, 0, 15, 0, 20, 5], data[0].Target.ToArray());
        Assert.Equal(0, data[1].Target.Size(0));
        File.WriteAllText(At("bad.json"), "{}");
        Assert.Throws<InvalidDataException>(() => DetectionDataset.FromCoco(folder.File("photos"), At("bad.json")));
    }

    /// <summary>Every number in a mask gets a box, transforms move it, and batches are filled up.</summary>
    [Fact]
    public void BoxesFromMasksFollowThePhoto() {
        Photos("a", "b", "unmasked");
        float[] numbers = new float[200];
        numbers[2 * 20 + 3] = numbers[4 * 20 + 6] = 1 / 255f;                    // object 1 from (3, 2) to (6, 4)
        numbers[9 * 20 + 19] = 5 / 255f;                                        // object 5 in the corner
        ImageFile.WritePng(At("masks/a_m.png"), Tensor.FromArray(numbers, 1, 10, 20));
        ImageFile.WritePng(At("masks/b_m.png"), Tensor.Zeros(1, 10, 20));
        DetectionDataset data = DetectionDataset.FromMasks(folder.File("photos"), folder.File("masks"), "thing", "_m");
        Assert.Equal(2, data.Count);
        Assert.Equal([0, 3, 2, 7, 5, 0, 19, 9, 20, 10], data[0].Target.ToArray());

        Func<Sample, Random, Sample> flip = new Compose(new RandomHorizontalFlip(1), new Resize(20, 20), new ColorJitter(0.1f)).OnBoxes();
        Check.Close([0, 13, 4, 17, 10, 0, 0, 18, 1, 20], flip(data[0], new Random(1)).Target.ToArray(), 1e-4);
        Assert.Equal([0, 5], flip(data[1], new Random(1)).Target.Shape);
        using PackedDataset packed = PackedDataset.Create(At("p.pack"), data, new Resize(16, 16).OnBoxes(), compact: true);
        Assert.Equal([0, 5], packed[1].Target.Shape);

        Sample batch = new DataLoader(data, 2, collate: Collate.Boxes).First();
        Assert.Equal([2, 2, 5], batch.Target.Shape);
        Assert.Equal(-1, batch.Target.ToArray()[10]);
        Assert.Equal([1, 1, 5], new DataLoader(new Subset<Sample>(data, [1]), 1, collate: Collate.Boxes).First().Target.Shape);

        Sample joined = TransformExtensions.Mosaic(data, 24, 32, 1)(data[0], new Random(2));
        Assert.Equal([3, 24, 32], joined.Input.Shape);
        Assert.True(joined.Target.Size(0) >= 2);
        Assert.All(joined.Target.ToArray().Chunk(5), row => Assert.True(row[1] >= 0 && row[1] < row[3] && row[3] <= 32 && row[2] < row[4] && row[4] <= 24));
        Assert.Equal([3, 24, 32], TransformExtensions.Mosaic(data, 24, 32, 0)(data[0], new Random(2)).Input.Shape);
        Assert.Throws<ArgumentException>(() => new Resize(4, 4).OnBoxes()(new Sample(Tensor.Zeros(1, 4, 4), Tensor.Full(1)), new Random(1)));
    }

    /// <summary>Checks that the number in each pixel belongs to the box around it, and that each box fits tightly.</summary>
    static void CheckMasks(Sample sample, double tolerance = 1.01) {
        MultiSample named = Assert.IsType<MultiSample>(sample);
        float[][] rows = [.. named.Targets["objects"].ToArray().Chunk(5)];
        Tensor masks = named.Targets["masks"];
        Assert.Equal(named.Inputs["image"].Shape[1..], masks.Shape);
        float[] numbers = masks.ToArray();
        Assert.All(numbers, number => Assert.InRange(number, 0, rows.Length));
        foreach ((int index, float[] row) in rows.Index()) {
            (int X, int Y)[] own = [.. Enumerable.Range(0, numbers.Length).Where(i => numbers[i] == index + 1).Select(i => (i % masks.Size(1), i / masks.Size(1)))];
            Assert.NotEmpty(own);
            Assert.Equal(row[1], own.Min(pixel => pixel.X), tolerance);
            Assert.Equal(row[2], own.Min(pixel => pixel.Y), tolerance);
            Assert.Equal(row[3], own.Max(pixel => pixel.X) + 1, tolerance);
            Assert.Equal(row[4], own.Max(pixel => pixel.Y) + 1, tolerance);
        }
    }

    /// <summary>Filled rectangles in masks keep their numbers together with their boxes through every step up to the batch.</summary>
    [Fact]
    public void MasksFollowTheirBoxes() {
        foreach (string name in new[] { "a", "b", "c", "d" }) {
            ImageFile.WritePng(At($"photos/{name}.png"), Tensor.Rand(3, 40, 60));
            // Numbers with gaps, as in files from which objects were deleted.
            ImageFile.WritePng(At($"masks/{name}.png"), Tensor.FromArray([.. Enumerable.Range(0, 2400).Select(i => (i % 60, i / 60) switch {
                ( >= 2 and < 14, >= 3 and < 20) => 9 / 255f, ( >= 14 and < 30, >= 10 and < 34) => 2 / 255f, ( >= 40 and < 58, >= 5 and < 36) => 4 / 255f, _ => 0
            })], 1, 40, 60));
        }
        DetectionDataset boxes = DetectionDataset.FromMasks(folder.File("photos"), folder.File("masks"), "thing"), data = boxes.WithMasks();
        Assert.Equal(boxes[0].Target.ToArray(), ((MultiSample) data[0]).Targets["objects"].ToArray());
        Assert.NotEqual(boxes.Version, data.Version);
        Assert.Same(data, data.WithMasks());
        CheckMasks(data[0], 0);
        Func<Sample, Random, Sample> crop = new Compose(new RandomHorizontalFlip(), new RandomResizedCrop(48, 48, SmallestShare: 0.3f), new ColorJitter(0.1f)).OnBoxes(), mosaic = TransformExtensions.Mosaic(data, 64, 64, 1);
        for (int seed = 0; seed < 20; seed++) {
            CheckMasks(crop(data[seed % 4], new Random(seed)));
            Sample joined = mosaic(data[seed % 4], new Random(seed));
            CheckMasks(joined);
            Assert.Equal(12, ((MultiSample) joined).Targets["objects"].Size(0));
        }
        using PackedDataset packed = PackedDataset.Create(At("m.pack"), data, new Resize(32, 48).OnBoxes(), compact: true);
        CheckMasks(packed[1]);
        MultiSample batch = Assert.IsType<MultiSample>(new DataLoader(packed, 4, collate: Collate.Boxes, transform: crop).First());
        Assert.Equal([4, 48, 48], batch.Targets["masks"].Shape);
        Assert.Equal([4, 3, 48, 48], batch.Input.Shape);
    }

    /// <summary>Outlines of COCO as polygons, as runs, and as packed runs. A small object in front of a large one stays visible.</summary>
    [Fact]
    public void ReadsOutlinesOfCoco() {
        Photos("a", "b");
        File.WriteAllText(At("coco.json"), """
            {"images": [{"id": 1, "file_name": "a.png"}, {"id": 2, "file_name": "b.png"}], "categories": [{"id": 1, "name": "cat"}], "annotations": [
              {"image_id": 1, "category_id": 1, "bbox": [6, 2, 2, 2], "segmentation": [[6, 2, 8, 2, 8, 4, 6, 4]]},
              {"image_id": 1, "category_id": 1, "bbox": [4, 0, 10, 8], "segmentation": [[4, 0, 9, 0, 9, 8, 4, 8], [12, 0, 14, 0, 14, 8, 12, 8]]},
              {"image_id": 2, "category_id": 1, "bbox": [4, 0, 3, 3], "segmentation": {"size": [10, 20], "counts": [40, 3, 7, 3, 7, 3, 137]}},
              {"image_id": 2, "category_id": 1, "bbox": [4, 0, 2, 3], "segmentation": {"size": [10, 20], "counts": "X1370\\4"}}]}
            """);
        DetectionDataset data = DetectionDataset.FromCoco(folder.File("photos"), At("coco.json")).WithMasks();
        float[] first = ((MultiSample) data[0]).Targets["masks"].ToArray(), second = ((MultiSample) data[1]).Targets["masks"].ToArray();
        Assert.Equal(4, first.Count(number => number is 1));
        Assert.Equal(5 * 8 + 2 * 8 - 4, first.Count(number => number is 2));
        Assert.Equal((1, 2, 0, 2), (first[2 * 20 + 6], first[2 * 20 + 8], first[2 * 20 + 10], first[2 * 20 + 12]));
        Assert.Equal([2, 2, 1, 0], second[(2 * 20 + 4)..(2 * 20 + 8)]);
        Assert.Equal(0, second[3 * 20 + 4]);

        File.WriteAllText(At("boxes.json"), """{"images": [{"id": 1, "file_name": "a.png"}], "categories": [{"id": 1, "name": "cat"}], "annotations": [{"image_id": 1, "category_id": 1, "bbox": [6, 2, 2, 2]}]}""");
        DetectionDataset plain = DetectionDataset.FromCoco(folder.File("photos"), At("boxes.json"));
        Assert.Contains("segmentation", Assert.Throws<InvalidDataException>(plain.WithMasks).Message);
        File.WriteAllText(At("labels/a.txt"), "0 0.5 0.5 0.5 0.4");
        Assert.Throws<InvalidOperationException>(DetectionDataset.FromYolo(folder.File("photos"), folder.File("labels"), ["cat"]).WithMasks);
    }

    /// <summary>Borders appear only between two objects, and without them the objects are separate areas.</summary>
    [Fact]
    public void BordersSeparateObjects() {
        Tensor numbers = Tensor.FromArray([7, 7, 7, 3, 3, 3, 0, 5,
                                           7, 7, 7, 3, 3, 3, 0, 5], 2, 8);
        Tensor classes = ObjectNumbers.WithBorders(numbers);
        Assert.Equal([1, 1, 2, 2, 1, 1, 0, 1, 1, 1, 2, 2, 1, 1, 0, 1], classes.ToArray());
        Assert.Equal([1, 1, 0, 0, 2, 2, 0, 3, 1, 1, 0, 0, 2, 2, 0, 3], ObjectNumbers.Separate(classes).ToArray());
        Assert.Equal(2, ObjectNumbers.Separate(classes, leastArea: 3).Max().Item());
        Assert.Equal(2, ObjectNumbers.Separate(numbers.Gt(0)).Max().Item());                        // without borders, two of the three melt into one
        Assert.Equal(1, ObjectNumbers.Separate(Tensor.FromArray([1, 1, 1, 0, 0, 1, 1, 1, 1], 3, 3)).Max().Item());
        Assert.Equal(2, ObjectNumbers.Separate(Tensor.FromArray([1, 0, 0, 1], 2, 2)).Max().Item());                // only a corner
    }
}
