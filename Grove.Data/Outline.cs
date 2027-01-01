using System.Text.Json;
using Grove.Core;

namespace Grove.Data;

/// <summary>The shape of one object in a COCO file: either polygons, or runs of pixels outside and inside, column by column.</summary>
sealed record Outline(float[][] Polygons, int[] Runs, int RunHeight, int RunWidth) {
    /// <summary>Reads a "segmentation".</summary>
    public static Outline Read(JsonElement segmentation) {
        if (segmentation.ValueKind is JsonValueKind.Array) {
            float[][] polygons = [.. segmentation.EnumerateArray().Select(polygon => polygon.EnumerateArray().Select(value => value.GetSingle()).ToArray())];
            return Array.TrueForAll(polygons, polygon => polygon.Length >= 6 && polygon.Length % 2 is 0) ? new Outline(polygons, [], 0, 0)
                : throw new FormatException("A polygon needs at least three points with two numbers each.");
        }
        int[] size = [.. segmentation.GetProperty("size").EnumerateArray().Select(value => value.GetInt32())];
        JsonElement counts = segmentation.GetProperty("counts");
        return new Outline([], counts.ValueKind is JsonValueKind.String ? Unpack(counts.GetString()!) : [.. counts.EnumerateArray().Select(value => value.GetInt32())], size[0], size[1]);
    }

    /// <summary>Draws the number of each object, counted from 1. Small objects are drawn last, so they stay visible in front of large ones.</summary>
    public static Tensor Draw(IReadOnlyList<Outline> outlines, int height, int width) {
        float[] numbers = new float[height * width];
        foreach ((int index, bool[] inside) in outlines.Select((outline, index) => (index, outline.Fill(height, width))).OrderByDescending(entry => entry.Item2.Count(pixel => pixel))) {
            for (int i = 0; i < numbers.Length; i++) {
                if (inside[i]) {
                    numbers[i] = index + 1;
                }
            }
        }
        return Tensor.FromArray(numbers, height, width);
    }

    /// <summary>Marks each pixel whose middle is inside.</summary>
    private bool[] Fill(int height, int width) {
        bool[] inside = new bool[height * width];
        if (Runs.Length > 0) {
            if (RunHeight != height || RunWidth != width || Runs.Sum() != height * width) {
                throw new InvalidDataException($"A mask of {RunHeight} x {RunWidth} pixels does not fit a photo of {height} x {width}.");
            }
            int place = 0;
            foreach ((int index, int length) in Runs.Index()) {
                for (int end = place + length; place < end; place++) {
                    inside[place % height * width + place / height] = index % 2 is 1;
                }
            }
            return inside;
        }
        foreach (float[] polygon in Polygons) {
            for (int y = 0; y < height; y++) {
                // Where the line through the middle of this row crosses the edges. Between the first and the second crossing is inside, and so on.
                float middle = y + 0.5f;
                List<float> crossings = [];
                for (int i = 0; i < polygon.Length; i += 2) {
                    int next = (i + 2) % polygon.Length;
                    float x1 = polygon[i], y1 = polygon[i + 1], x2 = polygon[next], y2 = polygon[next + 1];
                    if (y1 <= middle != y2 <= middle) {
                        crossings.Add(x1 + (middle - y1) / (y2 - y1) * (x2 - x1));
                    }
                }
                crossings.Sort();
                for (int pair = 0; pair + 1 < crossings.Count; pair += 2) {
                    int end = Math.Clamp((int) MathF.Ceiling(crossings[pair + 1] - 0.5f), 0, width);
                    for (int x = Math.Clamp((int) MathF.Ceiling(crossings[pair] - 0.5f), 0, width); x < end; x++) {
                        inside[y * width + x] = true;
                    }
                }
            }
        }
        return inside;
    }

    /// <summary>Reads the packed form of the runs: 5 bits per letter, and from the fourth run on only the difference to the one two before.</summary>
    static int[] Unpack(string text) {
        List<int> runs = [];
        for (int place = 0; place < text.Length;) {
            int value = 0, shift = 0, letter;
            do {
                letter = place < text.Length ? text[place++] - 48 : throw new FormatException("The packed mask is cut off.");
                value |= (letter & 31) << shift;
                shift += 5;
            } while ((letter & 32) is not 0);
            if ((letter & 16) is not 0 && shift < 32) {
                value |= -1 << shift;
            }
            runs.Add(runs.Count > 2 ? value + runs[^2] : value);
        }
        return [.. runs];
    }
}
