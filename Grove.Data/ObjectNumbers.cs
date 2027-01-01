using Grove.Core;

namespace Grove.Data;

/// <summary>Turns pictures with a number per object into classes, and back. So a network that only knows classes of pixels, such as a U-Net, can count objects that touch.</summary>
/// <remarks>Works well for round things such as cells. Objects that overlap, or consist of several parts, need a <c>MaskDetector</c>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="ObjectNumbers" /></example>
public static class ObjectNumbers {
    /// <summary>Class of pixels that belong to no object.</summary>
    public const int Background = 0;

    /// <summary>Class of pixels inside an object.</summary>
    public const int Inside = 1;

    /// <summary>Class of pixels where two objects meet.</summary>
    public const int Border = 2;

    /// <summary>Makes three classes: background, inside, and the border between two objects. Train a network on them.</summary>
    /// <param name="numbers">Number of the object in each pixel, or 0, [height, width].</param>
    /// <param name="reach">A pixel of an object belongs to the border if another object is at most this many pixels away. More is easier to learn, but swallows small objects.</param>
    /// <returns>Class of each pixel, [height, width].</returns>
    public static Tensor WithBorders(Tensor numbers, int reach = 1) {
        ArgumentOutOfRangeException.ThrowIfLessThan(reach, 1);
        int height = numbers.Size(0), width = numbers.Size(1);
        float[] values = numbers.ToArray();
        return Tensor.FromArray([.. Enumerable.Range(0, values.Length).Select(place => values[place] <= 0 ? Background : IsNearOther(place) ? (float) Border : Inside)], height, width);

        bool IsNearOther(int place) {
            int y = place / width, x = place % width;
            for (int row = Math.Max(0, y - reach); row <= Math.Min(height - 1, y + reach); row++) {
                for (int column = Math.Max(0, x - reach); column <= Math.Min(width - 1, x + reach); column++) {
                    float other = values[row * width + column];
                    if (other > 0 && other != values[place]) {
                        return true;
                    }
                }
            }
            return false;
        }
    }

    /// <summary>Gives each separate area of a class a number of its own. Pixels that touch only at a corner are separate.</summary>
    /// <param name="classes">Class of each pixel, [height, width], such as the answer of a network.</param>
    /// <param name="leastArea">Areas with fewer pixels are left out.</param>
    /// <param name="wanted">The class whose areas are numbered.</param>
    /// <returns>Number of the area in each pixel, from 1 and without gaps, or 0, [height, width]. The largest number is the count.</returns>
    public static Tensor Separate(Tensor classes, int leastArea = 1, int wanted = Inside) {
        int height = classes.Size(0), width = classes.Size(1), found = 0;
        float[] values = classes.ToArray(), numbers = new float[values.Length];
        bool[] seen = new bool[values.Length];
        for (int start = 0; start < values.Length; start++) {
            if (seen[start] || values[start] != wanted) {
                continue;
            }
            List<int> area = [start];
            seen[start] = true;
            for (int next = 0; next < area.Count; next++) {
                int place = area[next], x = place % width;
                Visit(place - width, place >= width);
                Visit(place + width, place + width < values.Length);
                Visit(place - 1, x > 0);
                Visit(place + 1, x + 1 < width);
            }
            if (area.Count >= leastArea) {
                found++;
                area.ForEach(place => numbers[place] = found);
            }

            void Visit(int place, bool exists) {
                if (exists && !seen[place] && values[place] == wanted) {
                    seen[place] = true;
                    area.Add(place);
                }
            }
        }
        return Tensor.FromArray(numbers, height, width);
    }
}
