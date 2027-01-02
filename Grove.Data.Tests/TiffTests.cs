using System.Buffers.Binary;

namespace Grove.Data.Tests;

/// <summary>Tests for TIFF files. Each file in Images/Tiff has a PFM file next to it with the values it was made from, or that Pillow finds. The channels stand one below the other there, and the name ends with how many there are.</summary>
public class TiffTests {
    static string Image(string name) => Path.Combine(AppContext.BaseDirectory, "Images", name);

    /// <summary>All kinds of numbers, compression, strips, tiles and byte orders give exactly the stored values.</summary>
    [Fact]
    public void EveryLayout() {
        string[] files = Directory.GetFiles(Image("Tiff"), "*.tif");
        Assert.True(files.Length >= 17);
        foreach (string path in files) {
            string values = Assert.Single(Directory.GetFiles(Image("Tiff"), Path.GetFileNameWithoutExtension(path) + ".*.pfm"));
            int channels = int.Parse(values.Split('.')[^2]);
            Tensor expected = ImageFile.Read(values), actual = ImageFile.Read(path);
            Assert.Equal([channels, expected.Size(1) / channels, expected.Size(2)], actual.Shape);
            Check.Close(expected.ToArray(), actual, 1e-7);
        }
    }

    /// <summary>Files with more channels than colors keep all of them, and can also be read as colors.</summary>
    [Fact]
    public void ManyChannels() {
        Tensor all = ImageFile.Read(Image("Tiff/bands7.tif")), color = ImageFile.Read(Image("Tiff/bands7.tif"), 3);
        Assert.Equal(7, all.Size(0));
        Check.Close(all.Slice(0, 0, 3).ToArray(), color);
    }

    /// <summary>Pages can be read one by one or together.</summary>
    [Fact]
    public void Pages() {
        string path = Image("pages.tif");
        Tensor expected = ImageFile.Read(Image("pages.png")), pages = ImageFile.ReadPages(path);
        Check.Close([4, 1, 9, 17], expected.ToArray(), pages);
        Check.Close(pages.Slice(0, 2, 3).ToArray(), ImageFile.Read(path, page: 2));
        Check.Close(pages.Slice(0, 0, 1).ToArray(), ImageFile.Read(path));
        Assert.Equal([4, 3, 9, 17], ImageFile.ReadPages(path, 3).Shape);
        Assert.Contains("4 pages", Assert.Throws<InvalidDataException>(() => ImageFile.Read(path, page: 4)).Message);
        Assert.Equal([1, 1, 36, 17], ImageFile.ReadPages(Image("pages.png")).Shape);
        Assert.Throws<InvalidDataException>(() => ImageFile.Read(Image("pages.png"), page: 1));
    }

    /// <summary>Smaller copies of an image are not pages, pages of different sizes do not fit together, and pages in a circle do not hang.</summary>
    [Fact]
    public void UnusualPages() {
        (int, int)[] small = Settings(1, 1), wide = Settings(2, 1);
        Check.Close([1, 1, 2], [1, 0.2f], ImageFile.Decode(Tiff([[.. small, (254, 1)], wide])));
        Assert.Equal([1, 1, 1, 2], ImageFile.DecodePages(Tiff([wide, [.. small, (254, 1)]])).Shape);
        Assert.Contains("another size", Assert.Throws<InvalidDataException>(() => ImageFile.DecodePages(Tiff([wide, small]))).Message);
        byte[] circle = Tiff([wide]);
        BinaryPrimitives.WriteInt32LittleEndian(circle.AsSpan(circle.Length - 4), 12);
        Assert.Contains("circle", Assert.Throws<InvalidDataException>(() => ImageFile.Decode(circle)).Message);
    }

    /// <summary>Masks keep their numbers in every format that is made for it.</summary>
    [Fact]
    public void Numbers() {
        Check.Close([1, 2], [255, 51], ImageFileNumbers(Tiff([Settings(2, 1)]), ".tif"));
        Tensor deep = ImageFile.ReadNumbers(Image("Tiff/gray16-lzw-tiles-big.tif"));
        Check.Close((ImageFile.Read(Image("Tiff/gray16-lzw-tiles-big.tif")) * 65535f).ToArray(), deep, 0.01);
        foreach (string name in new[] { "interlaced.gif", "plain.gif", "bits4.bmp", "bits1.bmp" }) {
            // Without the palette of the file, only the pattern can be compared: the same number is always the same color.
            Tensor numbers = ImageFile.ReadNumbers(Image("Other/" + name)), colors = ImageFile.Read(Image("Other/" + name));
            Assert.Equal([15, 23], numbers.Shape);
            Assert.True(numbers.Max().Item() > 0);
            float[] number = numbers.ToArray(), color = colors.ToArray();
            Assert.All(Enumerable.Range(0, number.Length).GroupBy(i => number[i]), group => Assert.Single(group.Select(i => (color[i], color[345 + i], color[690 + i])).Distinct()));
        }
        Assert.Throws<InvalidDataException>(() => ImageFile.ReadNumbers(Image("Tiff/double.tif")));
        Assert.Throws<InvalidDataException>(() => ImageFile.ReadNumbers(Image("Tiff/rgb8-lzw.tif")));
        Assert.Contains("PNG, GIF, BMP or TIFF", Assert.Throws<InvalidDataException>(() => ImageFile.ReadNumbers(Image("gray.jpg"))).Message);
    }

    /// <summary>The rarer kinds are refused with the name of what is missing.</summary>
    [Theory]
    [InlineData(259, 7, "JPEG"), InlineData(259, 4, "fax"), InlineData(259, 50000, "Zstandard"), InlineData(262, 5, "CMYK"), InlineData(262, 6, "YCbCr"), InlineData(258, 12, "12 bits"), InlineData(339, 3, "floats")]
    public void RareKindsAreNamed(int tag, int value, string name)
        => Assert.Contains(name, Assert.Throws<NotSupportedException>(() => ImageFile.Decode(Tiff([[.. Settings(2, 1).Where(setting => setting.Item1 != tag), (tag, value)]]))).Message);

    /// <summary>Files for more than 4 GB are named too.</summary>
    [Fact]
    public void BigTiffIsNamed() => Assert.Contains("BigTIFF", Assert.Throws<NotSupportedException>(() => ImageFile.Decode([.. "II+\0\b\0\0\0"u8, .. new byte[8]])).Message);

    static Tensor ImageFileNumbers(byte[] file, string ending) {
        string path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ending);
        try {
            File.WriteAllBytes(path, file);
            return ImageFile.ReadNumbers(path);
        } finally {
            File.Delete(path);
        }
    }

    /// <summary>A gray image of 8 bits whose first two pixels are 255 and 51.</summary>
    static (int, int)[] Settings(int width, int height) => [(256, width), (257, height), (258, 8), (259, 1), (262, 1), (273, 8), (279, width * height)];

    /// <summary>Writes a file with the given pages. Each setting is one number.</summary>
    static byte[] Tiff((int Tag, int Value)[][] pages) {
        List<byte> file = [.. "II*\0"u8, 12, 0, 0, 0, 255, 51, 0, 0];
        for (int i = 0; i < pages.Length; i++) {
            file.AddRange(BitConverter.GetBytes((ushort) pages[i].Length));
            foreach ((int tag, int value) in pages[i].OrderBy(setting => setting.Tag)) {
                file.AddRange([.. BitConverter.GetBytes((ushort) tag), 4, 0, 1, 0, 0, 0, .. BitConverter.GetBytes(value)]);
            }
            file.AddRange(BitConverter.GetBytes(i == pages.Length - 1 ? 0 : file.Count + 4));
        }
        return [.. file];
    }
}
