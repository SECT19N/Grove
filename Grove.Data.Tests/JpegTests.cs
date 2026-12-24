namespace Grove.Data.Tests;

/// <summary>Tests for JPEG files, folders and tab-separated tables. Each JPEG has a PNG next to it with the pixels that libjpeg finds.</summary>
public class JpegTests {
    static string Image(string name) => Path.Combine(AppContext.BaseDirectory, "Images", name);

    /// <summary>All common kinds of JPEG give the same pixels as libjpeg, up to rounding.</summary>
    [Theory]
    [InlineData("color444"), InlineData("color422"), InlineData("color420"), InlineData("progressive"), InlineData("restart"), InlineData("gray"), InlineData("ink"), InlineData("turned")]
    public void EqualsLibjpeg(string name) {
        Tensor expected = ImageFile.Read(Image(name + ".png")), actual = ImageFile.Read(Image(name + ".jpg"));
        Assert.Equal(expected.Shape, actual.Shape);
        Tensor error = (expected - actual).Abs() * 255f;
        Assert.True(error.Max().Item() < 4 && error.Mean().Item() < 0.8, $"largest error {error.Max().Item()}, mean {error.Mean().Item()}");
    }

    /// <summary>Damaged files give a clear error, never a crash or a half-empty picture without notice.</summary>
    [Fact]
    public void DamagedFilesAreExplained() {
        foreach (string name in new[] { "color420.jpg", "progressive.jpg" }) {
            byte[] file = File.ReadAllBytes(Image(name));
            Assert.Throws<InvalidDataException>(() => ImageFile.Decode(file[..(file.Length / 2)]));
            Random random = new(1);
            for (int trial = 0; trial < 2000; trial++) {
                byte[] broken = [.. file];
                for (int i = 0; i < 3; i++) {
                    broken[random.Next(2, broken.Length)] = (byte) random.Next(256);
                }
                // A changed size in the header may ask for a huge image, which is only slow.
                if (Sized(broken) != Sized(file)) {
                    continue;
                }
                try {
                    ImageFile.Decode(broken);
                } catch (Exception error) when (error is InvalidDataException or NotSupportedException) {
                    // This is what callers expect.
                }
            }
        }
    }

    /// <summary>The bytes of the height and width in the header.</summary>
    static string Sized(byte[] file) {
        for (int i = 0; i < file.Length - 9; i++) {
            if (file[i] is 0xFF && file[i + 1] is (0xC0 or 0xC2)) {
                return Convert.ToHexString(file.AsSpan(i, 9));
            }
        }
        return "";
    }

    /// <summary>Classes can come from any level of folders, and unused images are reported.</summary>
    [Fact]
    public void NestedFolders() {
        string root = Directory.CreateTempSubdirectory().FullName;
        try {
            foreach (string path in new[] { "farm/cats/1.jpg", "farm/dogs/deep/2.JPG", "city/cats/3.png", "city/cats/4.webp", "5.png", "city/notes.txt" }) {
                string target = Path.Combine(root, path);
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                File.Copy(Image(path.EndsWith("png", StringComparison.Ordinal) ? "gray.png" : "color420.jpg"), target);
            }
            ImageFolder top = new(root);
            Assert.Equal(["city", "farm"], top.Classes);
            Assert.Equal([0, 1, 1], top.Labels);
            Assert.Equal(["4.webp", "5.png"], top.Skipped.Select(path => Path.GetFileName(path)).Order());
            Assert.Equal([3, 27, 35], top[0].Input.Shape);
            Assert.Equal(["cats", "deep"], new ImageFolder(root, classOf: ImageFolder.LastFolder).Classes);
            Assert.Equal(["city/cats", "farm/cats", "farm/dogs/deep"], new ImageFolder(root, classOf: ImageFolder.FolderPath).Classes);
            ImageFolder own = new(root, classOf: path => path.Contains("cats") ? "cat" : null, classes: ["dog", "cat"]);
            Assert.Equal([1, 1], own.Labels);
            Assert.Throws<ArgumentException>(() => new ImageFolder(root, classes: ["farm"]));
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Reading at reduced size gives nearly the same as reading everything and averaging.</summary>
    [Theory]
    [InlineData("color444"), InlineData("color420"), InlineData("color422"), InlineData("progressive"), InlineData("gray")]
    public void ReducedSize(string name) {
        Tensor full = ImageFile.Read(Image(name + ".jpg"));
        int height = full.Size(1), width = full.Size(2), side = Math.Min(height, width);
        foreach (int shrink in new[] { 2, 4, 8 }) {
            Tensor small = ImageFile.Read(Image(name + ".jpg"), shortSide: side / shrink);
            Assert.Equal([full.Size(0), (height + shrink - 1) / shrink, (width + shrink - 1) / shrink], small.Shape);
            // Whole blocks only. The last row and column cover less than a full square.
            int rows = height / shrink, columns = width / shrink;
            Tensor averages = full.Slice(1, 0, rows * shrink).Slice(2, 0, columns * shrink).Reshape(full.Size(0), rows, shrink, columns, shrink).Mean(4).Mean(2);
            float error = (averages - small.Slice(1, 0, rows).Slice(2, 0, columns)).Abs().Mean().Item();
            // Color that is stored at half width only gets blurred a little, as in libjpeg.
            Assert.True(error < 0.05, $"1/{shrink}: {error}");
        }
        Assert.Equal(full.Shape, ImageFile.Read(Image(name + ".jpg"), shortSide: side / 2 + 1).Shape);
        Assert.Equal([3, 18, 14], ImageFile.Read(Image("turned.jpg"), shortSide: 13).Shape);
    }

    /// <summary>The file ending chooses the separator, and quotes can be normal characters.</summary>
    [Fact]
    public void TabSeparated() {
        string path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".tsv");
        try {
            File.WriteAllText(path, "text\tlabel\na, b\t1\n\"c\td\"\t2\n");
            CsvTable table = CsvTable.Load(path);
            Assert.Equal(["a, b", "c\td"], table.Column("text"));
            Assert.Equal([1, 2], table.ToTensor("label").ToArray());
            File.WriteAllText(path, "text\tlabel\n\"open\t1\nend\t2\n");
            Assert.Throws<InvalidDataException>(() => CsvTable.Load(path));
            Assert.Equal(["\"open", "end"], CsvTable.Load(path, quotes: false).Column("text"));
        } finally {
            File.Delete(path);
        }
    }
}
