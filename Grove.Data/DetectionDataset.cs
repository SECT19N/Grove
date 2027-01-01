using System.Globalization;
using System.Text;
using System.Text.Json;
using Grove.Core;

namespace Grove.Data;

/// <summary>Photos with boxes around objects. The input of each sample is the photo, and each row of its target is one object: class, left, top, right and bottom in pixels.</summary>
/// <remarks>
/// <para>Use it to find objects and where they are. Train a <c>Detector</c> on it.</para>
/// <para>With <see cref="WithMasks"/>, each sample also has the shapes of its objects.</para>
/// <para>Use <see cref="TransformExtensions.OnBoxes"/> to resize and augment, and <see cref="Collate.Boxes"/> to join photos with different numbers of objects. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</para>
/// </remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="DetectionDataset" /></example>
public sealed class DetectionDataset : IDataset<Sample>, IVersioned {
    /// <summary>Numbers per object: its class and its box.</summary>
    public const int ObjectSize = 5;

    /// <summary>Class of rows that only fill up a batch.</summary>
    public const int NoObject = -1;

    /// <summary>Name of the photo in samples with masks.</summary>
    public const string ImageName = "image";

    /// <summary>Name of the rows of objects in samples with masks.</summary>
    public const string ObjectsName = "objects";

    /// <summary>Name of the object numbers per pixel in samples with masks.</summary>
    public const string MasksName = "masks";

    /// <summary>Returns the number of the object in each pixel for a photo of the given height and width, [height, width]. The first object has the number 1.</summary>
    private delegate Tensor MaskReader(int height, int width);

    /// <summary>Returns the rows of all objects for a photo of the given height and width.</summary>
    private delegate float[] ObjectReader(int height, int width);

    private readonly (string Image, ObjectReader Objects)[] entries;
    private readonly string source;
    private readonly MaskReader[]? masks;
    private readonly Func<DetectionDataset>? withMasks;

    private DetectionDataset(IEnumerable<string> classes, List<(string Image, ObjectReader Objects)> entries, string source, List<MaskReader>? masks = null, Func<DetectionDataset>? withMasks = null) {
        if (entries.Count is 0) {
            throw new ArgumentException($"There are no photos with boxes in {source}.");
        }
        Classes = [.. classes];
        this.entries = [.. entries];
        this.source = source;
        this.masks = masks?.ToArray();
        this.withMasks = withMasks;
    }

    /// <summary>Names of the classes.</summary>
    public string[] Classes { get; }

    /// <inheritdoc/>
    public int Count => entries.Length;

    /// <inheritdoc/>
    public Sample this[int index] {
        get {
            Tensor photo = ImageFile.Read(entries[index].Image, 3);
            float[] objects = entries[index].Objects(photo.Size(1), photo.Size(2));
            Tensor rows = Tensor.FromArray(objects, objects.Length / ObjectSize, ObjectSize);
            if (masks is null) {
                return new Sample(photo, rows);
            }
            Tensor numbers = masks[index](photo.Size(1), photo.Size(2));
            return numbers.Shape.AsSpan().SequenceEqual(photo.Shape.AsSpan(1)) ? new MultiSample(new Dictionary<string, Tensor> { [ImageName] = photo }, new Dictionary<string, Tensor> { [ObjectsName] = rows, [MasksName] = numbers })
                : throw new InvalidDataException($"{entries[index].Image} has {photo.Size(1)} x {photo.Size(2)} pixels, but its mask {numbers.Size(0)} x {numbers.Size(1)}.");
        }
    }

    /// <summary>The same photos, together with the shape of each object. Train a <c>MaskDetector</c> on them.</summary>
    /// <returns>A dataset of <see cref="MultiSample"/> with the input "image" and the targets "objects" and "masks". In the masks, [height, width], each pixel holds the row of its object, counted from 1, or 0. Where objects overlap, a pixel belongs to only one of them.</returns>
    /// <exception cref="InvalidOperationException">The data has only boxes, as YOLO files do.</exception>
    public DetectionDataset WithMasks() => masks is not null ? this
        : withMasks?.Invoke() ?? throw new InvalidOperationException("This data has only boxes and no shapes. Use FromMasks, or FromCoco with outlines.");

    /// <inheritdoc/>
    public string Version => $"{(masks is null ? "boxes" : "masks")}|{source}|{string.Join(',', Classes)}|" + string.Join('|', entries.Select(entry => $"{entry.Image}:{Stamp(entry.Image)}"));

    /// <summary>Reads the format of YOLO: one text file per photo with a line per object, "class centerX centerY width height", as shares of the photo.</summary>
    /// <param name="images">Folder with the photos.</param>
    /// <param name="labels">Folder with the text files, arranged in the same way. A photo without a text file, or with an empty one, has no objects.</param>
    /// <param name="classes">Names of the classes, in the order of their numbers.</param>
    /// <returns>The dataset.</returns>
    public static DetectionDataset FromYolo(string images, string labels, IReadOnlyList<string> classes) {
        List<(string, ObjectReader)> entries = [];
        StringBuilder version = new(labels);
        bool isAnyLabelled = false;
        foreach (string image in ImagesIn(images)) {
            string path = Path.Combine(labels, Path.ChangeExtension(Path.GetRelativePath(images, image), ".txt"));
            float[][] shares = [];
            if (File.Exists(path)) {
                isAnyLabelled = true;
                version.Append(Stamp(path));
                shares = ReadYolo(path, classes.Count);
            }
            entries.Add((image, (height, width) => [.. shares.SelectMany(own => Row(own[0], (own[1] - own[3] / 2) * width, (own[2] - own[4] / 2) * height,
                                                                                    (own[1] + own[3] / 2) * width, (own[2] + own[4] / 2) * height, height, width))]));
        }
        return isAnyLabelled ? new DetectionDataset(classes, entries, version.ToString()) : throw new ArgumentException($"No photo in {images} has a text file in {labels}.", nameof(labels));
    }

    static float[][] ReadYolo(string path, int classCount) {
        List<float[]> objects = [];
        foreach ((int line, string text) in File.ReadLines(path).Index()) {
            if (string.IsNullOrWhiteSpace(text)) {
                continue;
            }
            float[] numbers = [.. text.Split((char[]?) null, StringSplitOptions.RemoveEmptyEntries).Select(part => float.TryParse(part, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) ? value : float.NaN)];
            if (numbers.Length is not ObjectSize || !Array.TrueForAll(numbers, float.IsFinite) || numbers[0] < 0 || numbers[0] >= classCount || numbers[0] % 1 is not 0) {
                throw new InvalidDataException($"{path}, line {line + 1}: '{text}' is not a class from 0 to {classCount - 1} with center, width and height.");
            }
            objects.Add(numbers);
        }
        return [.. objects];
    }

    /// <summary>Reads the format of COCO: one JSON file with the lists "images", "annotations" and "categories".</summary>
    /// <param name="images">Folder with the photos.</param>
    /// <param name="annotations">The JSON file. Its class numbers may have gaps. Entries that mark a whole crowd are left out.</param>
    /// <returns>The dataset, with the photos that the file names.</returns>
    public static DetectionDataset FromCoco(string images, string annotations) => FromCoco(images, annotations, withMasks: false);

    private static DetectionDataset FromCoco(string images, string annotations, bool withMasks) {
        try {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(annotations));
            JsonElement root = document.RootElement;
            (long Id, string Name)[] categories = [.. root.GetProperty("categories").EnumerateArray().Select(entry => (entry.GetProperty("id").GetInt64(), entry.GetProperty("name").GetString()!)).OrderBy(entry => entry.Item1)];
            Dictionary<long, int> classes = categories.Index().ToDictionary(entry => entry.Item.Id, entry => entry.Index);
            Dictionary<long, List<float[]>> objects = [];
            Dictionary<long, List<Outline>> outlines = [];
            foreach (JsonElement entry in root.GetProperty("annotations").EnumerateArray()) {
                if (entry.TryGetProperty("iscrowd", out JsonElement crowd) && crowd.ToString() is "1" or "True") {
                    continue;
                }
                float[] box = [.. entry.GetProperty("bbox").EnumerateArray().Select(value => value.GetSingle())];
                long image = entry.GetProperty("image_id").GetInt64();
                if (!objects.TryGetValue(image, out List<float[]>? own)) {
                    objects[image] = own = [];
                }
                own.Add([classes[entry.GetProperty("category_id").GetInt64()], box[0], box[1], box[0] + box[2], box[1] + box[3]]);
                if (withMasks) {
                    if (!outlines.TryGetValue(image, out List<Outline>? shapes)) {
                        outlines[image] = shapes = [];
                    }
                    shapes.Add(entry.TryGetProperty("segmentation", out JsonElement segmentation) ? Outline.Read(segmentation)
                        : throw new InvalidDataException($"{annotations} has an object without a \"segmentation\", so only its box is known."));
                }
            }
            List<(string, ObjectReader)> entries = [];
            List<MaskReader> masks = [];
            foreach (JsonElement image in root.GetProperty("images").EnumerateArray()) {
                long id = image.GetProperty("id").GetInt64();
                List<float[]> own = objects.GetValueOrDefault(id, []);
                List<Outline> shapes = outlines.GetValueOrDefault(id, []);
                masks.Add((height, width) => Outline.Draw(shapes, height, width));
                entries.Add((Path.Combine(images, image.GetProperty("file_name").GetString()!), (height, width) => [.. own.SelectMany(row => Row(row[0], row[1], row[2], row[3], row[4], height, width))]));
            }
            return new DetectionDataset(categories.Select(entry => entry.Name), entries, $"{annotations}|{Stamp(annotations)}", withMasks ? masks : null, () => FromCoco(images, annotations, withMasks: true));
        } catch (Exception error) when (error is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or IndexOutOfRangeException) {
            throw new InvalidDataException($"{annotations} is not a COCO file: {error.Message}", error);
        }
    }

    /// <summary>Makes a box around every object in mask images, where each object has a number of its own and 0 is background.</summary>
    /// <param name="images">Folder with the photos.</param>
    /// <param name="masks">Folder with the masks as PNG files, arranged in the same way.</param>
    /// <param name="name">Name of the only class.</param>
    /// <param name="maskEnding">What the name of a mask has more than that of its photo.</param>
    /// <returns>The dataset, with the photos that have a mask.</returns>
    public static DetectionDataset FromMasks(string images, string masks, string name, string maskEnding = "") => FromMasks(images, masks, name, maskEnding, withMasks: false);

    private static DetectionDataset FromMasks(string images, string masks, string name, string maskEnding, bool withMasks) {
        List<(string, ObjectReader)> entries = [];
        List<MaskReader> readers = [];
        StringBuilder version = new(masks);
        foreach (string image in ImagesIn(images)) {
            string mask = Path.Combine(masks, Path.ChangeExtension(Path.GetRelativePath(images, image), null) + maskEnding + ".png");
            if (File.Exists(mask)) {
                version.Append(Stamp(mask));
                entries.Add((image, (_, _) => BoxesAround(ImageFile.ReadNumbers(mask))));
                readers.Add((_, _) => InOrder(ImageFile.ReadNumbers(mask)));
            }
        }
        return new DetectionDataset([name], entries, version.ToString(), withMasks ? readers : null, () => FromMasks(images, masks, name, maskEnding, withMasks: true));
    }

    /// <summary>The smallest box around the pixels of each number above 0, as class 0.</summary>
    static float[] BoxesAround(Tensor numbers) {
        SortedDictionary<int, (int Left, int Top, int Right, int Bottom)> boxes = [];
        float[] values = numbers.ToArray();
        int width = numbers.Size(1);
        for (int i = 0; i < values.Length; i++) {
            if (values[i] > 0) {
                int x = i % width, y = i / width, number = (int) values[i];
                boxes[number] = boxes.TryGetValue(number, out (int Left, int Top, int Right, int Bottom) box)
                    ? (Math.Min(box.Left, x), box.Top, Math.Max(box.Right, x + 1), y + 1) : (x, y, x + 1, y + 1);
            }
        }
        return [.. boxes.Values.SelectMany(box => (float[]) [0, box.Left, box.Top, box.Right, box.Bottom])];
    }

    /// <summary>Numbers the objects from 1 without gaps, in the order of their boxes.</summary>
    static Tensor InOrder(Tensor numbers) {
        float[] values = numbers.ToArray();
        Dictionary<float, int> places = values.Where(value => value > 0).Distinct().Order().Index().ToDictionary(entry => entry.Item, entry => entry.Index + 1);
        return Tensor.FromArray(Array.ConvertAll(values, value => value > 0 ? (float) places[value] : 0), numbers.Shape);
    }

    /// <summary>One object, cut off at the edges of the photo.</summary>
    static float[] Row(float index, float left, float top, float right, float bottom, int height, int width)
        => [index, Math.Clamp(left, 0, width), Math.Clamp(top, 0, height), Math.Clamp(right, 0, width), Math.Clamp(bottom, 0, height)];

    static string Stamp(string path) {
        FileInfo info = new(path);
        return $"{(info.Exists ? info.Length : 0)}:{info.LastWriteTimeUtc.Ticks};";
    }

    static IEnumerable<string> ImagesIn(string folder) => Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories)
        .Where(path => ImageFile.Extensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase)).Order(StringComparer.Ordinal);
}
