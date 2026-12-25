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
}
