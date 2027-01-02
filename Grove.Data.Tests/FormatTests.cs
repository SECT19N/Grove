using System.Buffers.Binary;

namespace Grove.Data.Tests;

/// <summary>Tests for the image formats besides JPEG. Each file in Images/Other has a PNG next to it with the pixels that Pillow finds (with libwebp for WebP), or for moving pictures those that a browser shows, one below the other.</summary>
public class FormatTests {
    static string Image(string name) => Path.Combine(AppContext.BaseDirectory, "Images", "Other", name);

    static string[] Files => [.. Directory.GetFiles(Image("")).Where(path => !File.Exists(Path.ChangeExtension(path, null)))];

    /// <summary>All files give the same pixels as another program.</summary>
    [Fact]
    public void EqualsOtherPrograms() {
        Assert.True(Files.Length >= 29);
        foreach (string path in Files.Where(path => !path.Contains("moving"))) {
            Tensor expected = ImageFile.Read(path + ".png", 4), actual = ImageFile.Read(path, 4);
            Assert.Equal(expected.Shape, actual.Shape);
            // What lies under a see-through pixel does not matter.
            Tensor error = ((expected - actual) * expected.Slice(0, 3, 4)).Abs() * 255f, opacity = (expected - actual).Slice(0, 3, 4).Abs();
            Assert.True(error.Max().Item() < 0.51 && opacity.Max().Item() < 1e-5, $"{path}: largest error {error.Max().Item()}");
        }
    }

    /// <summary>Without a wish for channels, the image has what is in the file.</summary>
    [Theory]
    [InlineData("gray.tga", 1), InlineData("plain.gif", 3), InlineData("see-through.gif", 4), InlineData("packed.tga", 4), InlineData("color.qoi", 3), InlineData("opacity.qoi", 4)]
    [InlineData("bits.pbm", 1), InlineData("text.pgm", 1), InlineData("color.ppm", 3), InlineData("bits4.bmp", 3), InlineData("key.png", 4)]
    [InlineData("lossy.webp", 3), InlineData("lossless.webp", 3), InlineData("lossy-opacity.webp", 4), InlineData("lossless-opacity.webp", 4)]
    public void KeepsChannels(string name, int channels) => Assert.Equal(channels, ImageFile.Read(Image(name)).Size(0));

    /// <summary>Every picture of an animation is the whole picture, also where the file holds only a changed part.</summary>
    /// <param name="name">A file with parts that are kept, cleared and put back afterwards.</param>
    /// <param name="seconds">How long the first pictures are shown.</param>
    [Theory]
    [InlineData("moving.gif", new[] { 0.62f, 1.42f, 0.31f, 2.1f, 1.05f, 1.28f, 2.18f, 1.72f }), InlineData("moving.webp", new[] { 0.05f, 0.007f, 0.01f, 0.12f, 0.07f, 1 }), InlineData("moving.png", new[] { 0.05f, 0.007f, 0.01f, 0.12f, 0.07f, 1, 0.04f })]
    public void AnimationEqualsBrowser(string name, float[] seconds) {
        Tensor expected = ImageFile.Read(Image(name + ".png"), 4);
        Animation clip = ImageFile.ReadAnimation(Image(name), channels: 4);
        (int frames, int height, int width) = (clip.Frames.Size(0), clip.Frames.Size(2), clip.Frames.Size(3));
        Assert.Equal(frames, clip.Total);
        Assert.Equal([4, frames * height, width], expected.Shape);
        expected = expected.Reshape(4, frames, height, width).Permute(1, 0, 2, 3);
        Tensor opacity = expected.Slice(1, 3, 4);
        Check.Close(opacity.ToArray(), clip.Frames.Slice(1, 3, 4), 1e-5);
        Check.Close((expected * opacity).ToArray(), clip.Frames * opacity, 1e-2);       // browsers round the colors after each picture
        Assert.Equal(seconds, clip.Seconds);

        Animation part = ImageFile.ReadAnimation(Image(name), channels: 4, start: 1, count: 2, every: 3);
        Assert.Equal([2, 4, height, width], part.Frames.Shape);
        Check.Close(clip.Frames.Slice(0, 4, 5).ToArray(), part.Frames.Slice(0, 1, 2));
        Assert.Equal([seconds[1], seconds[4]], part.Seconds);
        Assert.Equal(frames, part.Total);
        Assert.Contains($"{frames} frames", Assert.Throws<InvalidDataException>(() => ImageFile.ReadAnimation(Image(name), start: frames)).Message);
    }

    /// <summary>The first picture is what every other function uses, and a still image is an animation of one picture.</summary>
    [Fact]
    public void FirstPicture() {
        Check.Close(ImageFile.ReadAnimation(Image("moving.gif"), 3).Frames.Slice(0, 0, 1).ToArray(), ImageFile.Read(Image("moving.gif"), 3).Unsqueeze(0));
        Animation still = ImageFile.ReadAnimation(Image("color.qoi"));
        Assert.Equal([1, 3, 15, 23], still.Frames.Shape);
        Assert.Equal(1, still.Total);
        Assert.Throws<InvalidDataException>(() => ImageFile.ReadAnimation(Image("color.qoi"), start: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFile.ReadAnimation(Image("moving.gif"), every: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFile.ReadAnimation(Image("moving.gif"), channels: 2));
    }

    /// <summary>Damaged parts inside a WebP file are noticed, also if the sizes at the start are right.</summary>
    [Fact]
    public void WebpThatEndsTooEarly() {
        foreach (string name in new[] { "lossy.webp", "lossless.webp", "lossy-parts.webp" }) {
            byte[] file = File.ReadAllBytes(Image(name));
            int kept = (file.Length - 20) / 2;
            byte[] shorter = file[..(20 + kept)];
            BinaryPrimitives.WriteInt32LittleEndian(shorter.AsSpan(4), shorter.Length - 8);
            BinaryPrimitives.WriteInt32LittleEndian(shorter.AsSpan(16), kept);
            Assert.Throws<InvalidDataException>(() => ImageFile.Decode(shorter));
            Assert.Contains("cut off", Assert.Throws<InvalidDataException>(() => ImageFile.Decode(file[..^4])).Message);
        }
    }

    /// <summary>Half see-through frames mix with what is below them. A half see-through white over opaque red is light red.</summary>
    [Fact]
    public void HalfSeeThrough() {
        FrameCanvas canvas = new(1, 2);
        canvas.Place(new Pixels([1, 0, 0], 3, 1, 1), 0, 0);
        canvas.Place(new Pixels([1, 1, 1, 0.5f, 0, 1, 0, 0.5f], 4, 1, 2), 0, 0);
        Check.Close([1, 1, 2, 4], [1, 0.5f, 0.5f, 1, 0, 1, 0, 0.5f], Tensor.FromArray(canvas.ToPixels().Values, 1, 1, 2, 4));
    }

    /// <summary>PFM files hold floats from bottom to top. They are not changed.</summary>
    [Fact]
    public void FloatsStayAsTheyAre() {
        byte[] file = [.. "Pf\n2 2\n-1.0\n"u8, .. new float[] { 3, 4, -1.5f, 1000 }.SelectMany(BitConverter.GetBytes)];
        Check.Close([1, 2, 2], [-1.5f, 1000, 3, 4], ImageFile.Decode(file));
        Assert.Throws<InvalidDataException>(() => ImageFile.Decode(file[..^1]));
    }

    /// <summary>Two bytes per value keep all steps, and bits may stand without spaces.</summary>
    [Fact]
    public void NetpbmDetails() {
        Check.Close([1, 1, 2], [257 / 1000f, 1], ImageFile.Decode([.. "P5 2 1 1000\n"u8, 1, 1, 3, 232]));
        Check.Close([1, 2, 2], [1, 0, 0, 1], ImageFile.Decode([.. "P1 2 2 0110"u8]));
    }

    /// <summary>Formats that cannot be read are named, with what to do.</summary>
    [Theory]
    [InlineData("\0\0\0\u0018ftypheic\0\0\0\0mif1heic", "HEIC"), InlineData("\0\0\0\u0018ftypmif1\0\0\0\0mif1avif", "AVIF")]
    public void KnownButNotReadable(string start, string name) {
        string message = Assert.Throws<NotSupportedException>(() => ImageFile.Decode(System.Text.Encoding.Latin1.GetBytes(start))).Message;
        Assert.Contains(name, message);
        Assert.Contains("Convert it", message);
    }

    /// <summary>A few bytes cannot ask for a huge amount of memory, and too long animations say how to read a part.</summary>
    [Fact]
    public void SizeIsLimited() {
        byte[] huge = [.. "P6 50000 50000 255\n"u8];
        Assert.Contains("MostPixels", Assert.Throws<InvalidDataException>(() => ImageFile.Decode(huge)).Message);
        byte[] qoi = File.ReadAllBytes(Image("color.qoi"));
        BinaryPrimitives.WriteUInt32BigEndian(qoi.AsSpan(4), uint.MaxValue);
        Assert.Contains("MostPixels", Assert.Throws<InvalidDataException>(() => ImageFile.Decode(qoi)).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => ImageFile.MostPixels = 0);
        FrameChoice all = new(0, null, 1);
        Assert.Contains("start, count and every", Assert.Throws<InvalidDataException>(() => new FrameCollector(all, 1000, 1000, 1000, 3)).Message);
    }

    /// <summary>Damaged files of every kind give a clear error or a picture, in short time, and nothing else.</summary>
    [Fact]
    public void DamagedFilesAreExplained() {
        long before = ImageFile.MostPixels;
        ImageFile.MostPixels = 1_000_000;                               // a changed size may ask for a large picture, which is only slow
        try {
            string[] photos = [.. new[] { "color420.jpg", "progressive.jpg" }.Select(name => Path.Combine(AppContext.BaseDirectory, "Images", name))];
            string[] scans = Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "Images", "Tiff"), "*.tif");
            Parallel.ForEach(photos.Concat(Files).Concat(scans), new ParallelOptions { MaxDegreeOfParallelism = 4 }, path => {
                byte[] file = File.ReadAllBytes(path);
                Assert.Throws<InvalidDataException>(() => ImageFile.DecodeAnimation(file[..(file.Length / 2)]));
                Random random = new(1);
                for (int trial = 0; trial < 1000; trial++) {
                    byte[] broken = trial < 100 ? file[..random.Next(file.Length)] : [.. file];
                    for (int i = 0; i < 3 && trial >= 100; i++) {
                        // Half of the changes hit the header, where they do the most.
                        // In TIFF files the settings stand at the end.
                        int place = random.Next(2, i is 1 ? broken.Length : Math.Min(broken.Length, 60));
                        broken[i is 0 && path.EndsWith(".tif", StringComparison.Ordinal) ? Math.Max(2, broken.Length - place) : place] = (byte) random.Next(256);
                    }
                    try {
                        ImageFile.DecodeAnimation(path.EndsWith(".png", StringComparison.Ordinal) ? WithChecksums(broken) : broken);
                        ImageFile.DecodePages(broken);
                    } catch (Exception error) when (error is InvalidDataException or NotSupportedException) {
                        // This is what callers expect.
                    }
                }
            });
        } finally {
            ImageFile.MostPixels = before;
        }
    }

    /// <summary>Repairs the checksums of a PNG file, so that the damage gets further than the first check.</summary>
    static byte[] WithChecksums(byte[] file) {
        for (int position = 8; position + 12 <= file.Length;) {
            int length = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(position));
            if (length < 0 || length > file.Length - position - 12) {
                break;
            }
            BinaryPrimitives.WriteUInt32BigEndian(file.AsSpan(position + 8 + length), PngDecoder.Crc(file.AsSpan(position + 4, 4 + length)));
            position += 12 + length;
        }
        return file;
    }
}
