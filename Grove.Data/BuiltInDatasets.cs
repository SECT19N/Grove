using System.Buffers.Binary;
using System.Formats.Tar;
using System.IO.Compression;
using System.Security.Cryptography;
using Grove.Core;

namespace Grove.Data;

/// <summary>Small labelled images kept in memory as bytes. Inputs run from 0 to 1 and targets are class ids.</summary>
public class LabelledImages : IDataset<Sample> {
    private readonly byte[] pixels;
    private readonly int[] shape;
    private readonly int size;

    /// <summary>Creates the dataset.</summary>
    /// <param name="pixels">All images one after another, channel by channel.</param>
    /// <param name="labels">Class of each image.</param>
    /// <param name="classes">Class names.</param>
    /// <param name="shape">Channels, height and width.</param>
    public LabelledImages(byte[] pixels, byte[] labels, string[] classes, params int[] shape) {
        size = shape.Aggregate(1, (product, length) => product * length);
        if (pixels.Length != (long) labels.Length * size) {
            throw new InvalidDataException($"{labels.Length} labels do not fit {pixels.Length} pixels.");
        }
        this.pixels = pixels;
        this.shape = shape;
        Labels = Array.ConvertAll(labels, label => (int) label);
        Classes = classes;
    }

    /// <summary>Class of each image, for samplers.</summary>
    public int[] Labels { get; }

    /// <summary>Class names. A target of 2 means the third name.</summary>
    public string[] Classes { get; }

    /// <inheritdoc/>
    public int Count => Labels.Length;

    /// <inheritdoc/>
    public Sample this[int index] {
        get {
            float[] values = new float[size];
            ReadOnlySpan<byte> image = pixels.AsSpan(index * size, size);
            for (int i = 0; i < size; i++) {
                values[i] = image[i] / 255f;
            }
            return new Sample(Tensor.FromArray(values, shape), Tensor.Full(Labels[index]));
        }
    }
}

/// <summary>Well-known datasets. They use the network only when asked to download.</summary>
public static class BuiltInDatasets {
    static readonly string[] Digits = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
    static readonly string[] Clothes = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"];
    static readonly string[] Objects = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];

    /// <summary>Handwritten digits, 28 by 28 gray: 60,000 for training and 10,000 for testing.</summary>
    /// <param name="folder">Where the files are kept.</param>
    /// <param name="training">Training images instead of test images.</param>
    /// <param name="download">Fetch missing files (12 MB in total for both parts).</param>
    /// <returns>The dataset.</returns>
    public static LabelledImages Mnist(string folder, bool training, bool download = false)
        => ReadIdx(folder, "https://ossci-datasets.s3.amazonaws.com/mnist/", training, download, Digits, training
            ? ["440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609", "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"]
            : ["8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"]);

    /// <summary>Clothes in the same form as MNIST, but harder.</summary>
    /// <param name="folder">Where the files are kept. Use another folder than for MNIST, because the file names are equal.</param>
    /// <param name="training">Training images instead of test images.</param>
    /// <param name="download">Fetch missing files (31 MB in total for both parts).</param>
    /// <returns>The dataset.</returns>
    public static LabelledImages FashionMnist(string folder, bool training, bool download = false)
        => ReadIdx(folder, "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/", training, download, Clothes, training
            ? ["3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84", "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"]
            : ["346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073", "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"]);

    /// <summary>Photos of animals and vehicles, 32 by 32 in color: 50,000 for training and 10,000 for testing.</summary>
    /// <param name="folder">Where the file is kept.</param>
    /// <param name="training">Training images instead of test images.</param>
    /// <param name="download">Fetch the file if it is missing (170 MB).</param>
    /// <returns>The dataset.</returns>
    public static LabelledImages Cifar10(string folder, bool training, bool download = false) {
        string path = Fetch(folder, "https://www.cs.toronto.edu/~kriz/", "cifar-10-binary.tar.gz",
                            "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd", download);
        const int ImageSize = 3 * 32 * 32;
        SortedDictionary<string, byte[]> parts = new(StringComparer.Ordinal);
        using (GZipStream unpacked = new(File.OpenRead(path), CompressionMode.Decompress))
        using (TarReader archive = new(unpacked)) {
            while (archive.GetNextEntry() is TarEntry entry) {
                string name = Path.GetFileName(entry.Name);
                if (entry.DataStream is not null && name.EndsWith(".bin") && name.StartsWith(training ? "data_batch" : "test_batch")) {
                    using MemoryStream content = new();
                    entry.DataStream.CopyTo(content);
                    parts[name] = content.ToArray();
                }
            }
        }
        byte[] records = [.. parts.Values.SelectMany(part => part)];
        int count = records.Length / (ImageSize + 1);
        byte[] labels = new byte[count], pixels = new byte[count * ImageSize];
        for (int i = 0; i < count; i++) {
            labels[i] = records[i * (ImageSize + 1)];
            records.AsSpan(i * (ImageSize + 1) + 1, ImageSize).CopyTo(pixels.AsSpan(i * ImageSize));
        }
        return new LabelledImages(pixels, labels, Objects, 3, 32, 32);
    }

    static LabelledImages ReadIdx(string folder, string address, bool training, bool download, string[] classes, string[] checksums) {
        string prefix = training ? "train" : "t10k";
        (byte[] pixels, int[] shape) = ParseIdx(Unpack(Fetch(folder, address, $"{prefix}-images-idx3-ubyte.gz", checksums[0], download)));
        (byte[] labels, _) = ParseIdx(Unpack(Fetch(folder, address, $"{prefix}-labels-idx1-ubyte.gz", checksums[1], download)));
        return new LabelledImages(pixels, labels, classes, 1, shape[1], shape[2]);
    }

    /// <summary>Reads the simple array format of MNIST: a type code, the sizes, then the bytes.</summary>
    /// <param name="file">Unpacked file contents.</param>
    /// <returns>The bytes and the shape.</returns>
    internal static (byte[] Values, int[] Shape) ParseIdx(byte[] file) {
        if (file.Length < 4 || file[2] is not 8 || file.Length < 4 + 4 * file[3]) {
            throw new InvalidDataException("This is not an array of bytes in IDX format.");
        }
        int[] shape = new int[file[3]];
        for (int dim = 0; dim < shape.Length; dim++) {
            shape[dim] = BinaryPrimitives.ReadInt32BigEndian(file.AsSpan(4 + 4 * dim));
        }
        return (file[(4 + 4 * shape.Length)..], shape);
    }

    static byte[] Unpack(string path) {
        using GZipStream unpacked = new(File.OpenRead(path), CompressionMode.Decompress);
        using MemoryStream content = new();
        unpacked.CopyTo(content);
        return content.ToArray();
    }

    /// <summary>Returns the path of a file, downloading it first if that is allowed.</summary>
    static string Fetch(string folder, string address, string name, string checksum, bool download) {
        string path = Path.Combine(folder, name);
        if (!File.Exists(path)) {
            if (!download) {
                throw new FileNotFoundException($"{path} is missing. Pass download: true to fetch it from {address}{name}.", path);
            }
            Directory.CreateDirectory(folder);
            string partial = path + ".partial";                      // a stopped download must not look complete
            using (HttpClient client = new() { Timeout = TimeSpan.FromMinutes(30) })
            using (Stream source = client.GetStreamAsync(address + name).GetAwaiter().GetResult())
            using (FileStream target = File.Create(partial)) {
                source.CopyTo(target);
            }
            CheckSum(partial, checksum);
            File.Move(partial, path, overwrite: true);
            return path;
        }
        CheckSum(path, checksum);
        return path;
    }

    static void CheckSum(string path, string expected) {
        using FileStream file = File.OpenRead(path);
        if (!Convert.ToHexString(SHA256.HashData(file)).Equals(expected, StringComparison.OrdinalIgnoreCase)) {
            throw new InvalidDataException($"{path} has the wrong checksum. Delete it and download it again.");
        }
    }
}

/// <summary>Made-up data for trying out models.</summary>
public static class SyntheticData {
    /// <summary>Two-dimensional points on spiral arms, one class per arm.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="pointsPerClass">Points on each arm.</param>
    /// <param name="classes">Number of arms.</param>
    /// <param name="noise">How far points stray from their arm.</param>
    /// <returns>Inputs [points, 2] and class ids.</returns>
    public static TensorDataset Spirals(Random random, int pointsPerClass = 200, int classes = 3, float noise = 0.02f)
        => Points(random, pointsPerClass, classes, noise, (arm, place) => {
            double angle = 2 * Math.PI * arm / classes + 4 * place;
            return (place * Math.Cos(angle), place * Math.Sin(angle));
        });

    /// <summary>Two half circles that reach into each other.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="pointsPerClass">Points on each half circle.</param>
    /// <param name="noise">How far points stray.</param>
    /// <returns>Inputs [points, 2] and class ids.</returns>
    public static TensorDataset Moons(Random random, int pointsPerClass = 200, float noise = 0.1f)
        => Points(random, pointsPerClass, 2, noise, (moon, place) => moon is 0
            ? (Math.Cos(Math.PI * place), Math.Sin(Math.PI * place))
            : (1 - Math.Cos(Math.PI * place), 0.5 - Math.Sin(Math.PI * place)));

    /// <summary>Round clouds around random centers.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="pointsPerClass">Points in each cloud.</param>
    /// <param name="classes">Number of clouds.</param>
    /// <param name="spread">Standard deviation of a cloud. Centers lie within -5..5.</param>
    /// <returns>Inputs [points, 2] and class ids.</returns>
    public static TensorDataset Blobs(Random random, int pointsPerClass = 100, int classes = 3, float spread = 0.5f) {
        (double, double)[] centers = [.. Enumerable.Range(0, classes).Select(_ => (random.NextDouble() * 10 - 5, random.NextDouble() * 10 - 5))];
        return Points(random, pointsPerClass, classes, spread, (cloud, _) => centers[cloud]);
    }

    /// <summary>Targets that are a weighted sum of the inputs plus noise.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="count">Number of samples.</param>
    /// <param name="weights">True weight of each input.</param>
    /// <param name="bias">True offset.</param>
    /// <param name="noise">Standard deviation of the noise.</param>
    /// <returns>Inputs [count, features] and targets [count, 1].</returns>
    public static TensorDataset LinearRegression(Random random, int count, float[] weights, float bias = 0, float noise = 0.1f) {
        Tensor inputs = Normal(random, count, weights.Length);
        return new TensorDataset(inputs, inputs.MatMul(Tensor.FromArray(weights, weights.Length, 1)) + bias + noise * Normal(random, count, 1));
    }

    /// <summary>Sine waves of random speed and phase. The target is the same wave one step later.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="count">Number of waves.</param>
    /// <param name="length">Steps per wave.</param>
    /// <returns>Inputs and targets, both [count, length, 1].</returns>
    public static TensorDataset SineWaves(Random random, int count, int length) {
        float[] values = new float[count * (length + 1)];
        for (int wave = 0; wave < count; wave++) {
            double speed = 0.1 + 0.4 * random.NextDouble(), phase = 2 * Math.PI * random.NextDouble();
            for (int step = 0; step <= length; step++) {
                values[wave * (length + 1) + step] = (float) Math.Sin(speed * step + phase);
            }
        }
        Tensor waves = Tensor.FromArray(values, count, length + 1, 1);
        return new TensorDataset(waves.Slice(1, 0, length), waves.Slice(1, 1, length + 1));
    }

    static TensorDataset Points(Random random, int perClass, int classes, float noise, Func<int, double, (double X, double Y)> place) {
        float[] points = new float[perClass * classes * 2], labels = new float[perClass * classes];
        for (int i = 0; i < labels.Length; i++) {
            int label = i / perClass;
            (double x, double y) = place(label, (i % perClass + 0.5) / perClass);
            points[2 * i] = (float) x + noise * RandomOps.Normal(random);
            points[2 * i + 1] = (float) y + noise * RandomOps.Normal(random);
            labels[i] = label;
        }
        return new TensorDataset(Tensor.FromArray(points, labels.Length, 2), Tensor.FromArray(labels, labels.Length));
    }

    /// <summary>Normal random numbers from a given source.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="shape">Size of each dimension.</param>
    /// <returns>The tensor.</returns>
    internal static Tensor Normal(Random random, params int[] shape) {
        float[] values = new float[shape.Aggregate(1, (product, size) => product * size)];
        for (int i = 0; i < values.Length; i++) {
            values[i] = RandomOps.Normal(random);
        }
        return Tensor.FromArray(values, shape);
    }
}
