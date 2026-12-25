using System.Text;

namespace Grove.Data.Tests;

/// <summary>Tests for data that stays on disk.</summary>
public sealed class LargeDataTests : IDisposable {
    private readonly string folder = Directory.CreateTempSubdirectory().FullName;

    /// <summary>Removes the test files.</summary>
    public void Dispose() => Directory.Delete(folder, recursive: true);

    private string At(string name) => Path.Combine(folder, name);

    private ImageFolder MakeImages(int count) {
        Directory.CreateDirectory(At("images/a"));
        Directory.CreateDirectory(At("images/b"));
        for (int i = 0; i < count; i++) {
            ImageFile.WritePng(At($"images/{(i % 2 is 0 ? "a" : "b")}/{i}.png"), Tensor.Rand(3, 6 + i % 3, 8));
        }
        return new ImageFolder(At("images"));
    }

    /// <summary>Packed samples are the same as fresh ones, also when loaded from several threads.</summary>
    [Fact]
    public void PackedEqualsSource() {
        ImageFolder images = MakeImages(11);
        Func<Sample, Random, Sample> prepare = new ResizeShortSide(5).OnInput();
        int last = 0;
        using PackedDataset exact = PackedDataset.Create(At("exact.pack"), images, prepare, progress: done => last = done), compact = PackedDataset.Create(At("compact.pack"), images, compact: true);
        Assert.Equal((11, 11, true), (exact.Count, last, exact.WasWritten));
        Parallel.For(0, 11, i => {
            Sample fresh = prepare(images[i], new Random(0));
            Assert.Equal(fresh.Input.Shape, exact[i].Input.Shape);
            Assert.Equal(fresh.Input.ToArray(), exact[i].Input.ToArray());
            Assert.Equal(images[i].Input.ToArray(), compact[i].Input.ToArray());          // PNG files have 8 bits too
            Assert.Equal(images.Labels[i], compact[i].Target.Item());
        });
        Assert.True(new FileInfo(At("compact.pack")).Length < new FileInfo(At("exact.pack")).Length);
        TensorDataset negative = new(Tensor.Full(-1, 2, 3), Tensor.Zeros(2));
        Assert.Throws<ArgumentException>(() => PackedDataset.Create(At("negative.pack"), negative, compact: true));
        Assert.False(File.Exists(At("negative.pack")));
        TensorDataset rounded = new(Check.Of([1.0000001f, -0.0000001f], 1, 2), Tensor.Zeros(1));           // resizing can give such values
        using PackedDataset fine = PackedDataset.Create(At("rounded.pack"), rounded, compact: true);
        Assert.Equal([1, 0], fine[0].Input.ToArray());
    }

    /// <summary>Names stay, images shrink to 8 bits, and table rows keep their exact numbers.</summary>
    [Fact]
    public void PacksNamedSamples() {
        MultiTensorDataset data = new(new Dictionary<string, Tensor> { ["row"] = 1000 * Tensor.Randn(5, 3), ["photo"] = Tensor.Rand(5, 1, 4, 6) },
                                      new Dictionary<string, Tensor> { ["kind"] = Tensor.Arange(5), ["price"] = Tensor.Randn(5, 1) });
        Func<Sample, Random, Sample> prepare = new Resize(2, 3).OnInput("photo").Then(new FunctionTransform((row, _) => row / 10).OnInput("row"));
        using PackedDataset packed = PackedDataset.Create(At("named.pack"), data, prepare, compact: true);
        for (int i = 0; i < 5; i++) {
            MultiSample own = (MultiSample) packed[i], fresh = (MultiSample) prepare(data[i], new Random(0));
            Assert.Equal(["row", "photo"], own.Inputs.Keys);
            Assert.Equal(fresh.Inputs["row"].ToArray(), own.Inputs["row"].ToArray());
            Assert.Equal([1, 2, 3], own.Inputs["photo"].Shape);
            Check.Close(fresh.Inputs["photo"].ToArray(), own.Inputs["photo"], 0.003);
            Assert.Equal((i, fresh.Targets["price"].Item()), ((int) own.Targets["kind"].Item(), own.Targets["price"].Item()));
        }
        using PackedDataset again = PackedDataset.Create(At("named.pack"), data, prepare, compact: true);
        Assert.False(again.WasWritten);
        ListDataset<Sample> mixed = new([data[0], new Sample(Tensor.Ones(1), Tensor.Ones(1))]);
        Assert.Throws<ArgumentException>(() => PackedDataset.Create(At("mixed.pack"), mixed));
        Assert.Throws<ArgumentException>(() => new MultiTensorDataset(new Dictionary<string, Tensor> { ["a"] = Tensor.Ones(3) }, new Dictionary<string, Tensor> { ["b"] = Tensor.Ones(2) }));
    }

    /// <summary>The file is used again as long as it fits, and written again after any change or damage.</summary>
    [Fact]
    public void NoticesChanges() {
        ImageFolder images = MakeImages(6);
        bool Written(IDataset<Sample> source, int size = 5, bool compact = false) {
            using PackedDataset packed = PackedDataset.Create(At("p.pack"), source, new ResizeShortSide(size).OnInput(), compact);
            Assert.Equal(source.Count, packed.Count);
            return packed.WasWritten;
        }
        Assert.True(Written(images));
        Assert.False(Written(images));
        Assert.True(Written(images, size: 4));
        Assert.True(Written(images, size: 4, compact: true));
        File.SetLastWriteTimeUtc(At("images/a/2.png"), new DateTime(2020, 1, 1, 0, 0, 0, DateTimeKind.Utc));
        Assert.True(Written(images, size: 4, compact: true));
        Assert.True(Written(MakeImages(7), size: 4, compact: true));
        byte[] file = File.ReadAllBytes(At("p.pack"));
        File.WriteAllBytes(At("p.pack"), file[..(file.Length / 2)]);
        Assert.True(Written(new ImageFolder(At("images")), size: 4, compact: true));
        File.WriteAllText(At("p.pack"), "x");
        Assert.True(Written(new ImageFolder(At("images")), size: 4, compact: true));
    }

    /// <summary>Reading row by row gives the same as reading the whole table.</summary>
    [Theory]
    [InlineData("a,b\n1,2\n\n3,4", true)]
    [InlineData("a,b\r\n1,2\r\n\r\n3,\"x\r\ny, \"\"z\"\"\"\r\n", true)]
    [InlineData("a,b\n\"\",\"\"\"q\"\"\"\n ,\n\"1\",\n", true)]
    [InlineData("a,b\n5\",2\n", true)]
    [InlineData("a,b\n\"5,2\n", false)]
    [InlineData("ä,ö\nß,€", true)]
    public void CsvRowByRow(string text, bool quotes) {
        foreach (bool preamble in new[] { false, true }) {
            File.WriteAllText(At("t.csv"), text, new UTF8Encoding(preamble));
            CsvTable whole = CsvTable.Load(At("t.csv"), quotes: quotes);
            using CsvFile file = new(At("t.csv"), quotes: quotes);
            Assert.Equal(whole.Columns, file.Columns);
            Assert.Equal(whole.RowCount, file.Count);
            for (int column = 0; column < 2; column++) {
                Assert.Equal(whole.Column(whole.Columns[column]), Enumerable.Range(0, file.Count).Select(row => file[row][column]));
            }
        }
    }

    /// <summary>Rows larger than the reading block, samples from columns, and clear errors.</summary>
    [Fact]
    public void LargeRowsAndSamples() {
        string big = new('x', 1_500_000);
        File.WriteAllText(At("big.tsv"), $"name\tsize\tprice\n{big}\t1.5\t2\nshort\t\t3\nbad\tten\t4\nfew\n");
        using CsvFile file = new(At("big.tsv"));
        Assert.Equal(big, file[0][0]);
        IDataset<Sample> samples = file.ToSamples(["size"], "price");
        Assert.Equal((1.5f, 2f), (samples[0].Input.Item(), samples[0].Target.Item()));
        Assert.True(float.IsNaN(samples[1].Input.Item()));
        Assert.Contains("'ten' in column size", Assert.Throws<InvalidDataException>(() => samples[2]).Message);
        Assert.Contains("Data row 4", Assert.Throws<InvalidDataException>(() => file[3]).Message);
        Assert.Throws<ArgumentException>(() => file.ToSamples(["weight"], "price"));

        File.WriteAllText(At("lines.txt"), "one\r\n  \r\n\ntwo\n\tthree");
        using TextFile lines = new(At("lines.txt"));
        Assert.Equal(["one", "two", "\tthree"], Enumerable.Range(0, lines.Count).Select(i => lines[i]));
        File.WriteAllText(At("wide.txt"), "text", Encoding.Unicode);
        Assert.Throws<NotSupportedException>(() => new TextFile(At("wide.txt")));
        File.WriteAllText(At("open.csv"), "a\n\"never closed");
        Assert.Throws<InvalidDataException>(() => new CsvFile(At("open.csv")));
    }
}
