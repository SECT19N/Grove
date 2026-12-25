using Grove.Core;

namespace Grove.Data;

/// <summary>Maps the pixels of a new image to places in the old one. One mapping moves images, masks and boxes alike.</summary>
public sealed class Geometry {
    private readonly double[] toSource;

    /// <summary>Creates a mapping.</summary>
    /// <param name="toSource">3 by 3 matrix, row by row, that turns an output place (x, y, 1) into an input place. Pixel 0 covers 0 to 1.</param>
    /// <param name="height">Height of the new image.</param>
    /// <param name="width">Width of the new image.</param>
    public Geometry(double[] toSource, int height, int width) {
        this.toSource = toSource;
        Height = height;
        Width = width;
    }

    /// <summary>Height of the new image.</summary>
    public int Height { get; }

    /// <summary>Width of the new image.</summary>
    public int Width { get; }

    /// <summary>Takes a rectangle of the old image and stretches it over the new one. It may reach outside, and a negative size mirrors.</summary>
    /// <param name="left">Left edge in the old image.</param>
    /// <param name="top">Top edge in the old image.</param>
    /// <param name="sourceWidth">Width of the rectangle.</param>
    /// <param name="sourceHeight">Height of the rectangle.</param>
    /// <param name="height">Height of the new image.</param>
    /// <param name="width">Width of the new image.</param>
    /// <returns>The mapping.</returns>
    public static Geometry Rectangle(double left, double top, double sourceWidth, double sourceHeight, int height, int width)
        => new([sourceWidth / width, 0, left, 0, sourceHeight / height, top, 0, 0, 1], height, width);

    /// <summary>Turns, scales, slants and moves around the center. The size stays the same.</summary>
    /// <param name="height">Height of the image.</param>
    /// <param name="width">Width of the image.</param>
    /// <param name="degrees">Rotation, counterclockwise.</param>
    /// <param name="scale">Above 1 enlarges.</param>
    /// <param name="shearDegrees">Slant along the x axis.</param>
    /// <param name="moveX">Pixels to the right.</param>
    /// <param name="moveY">Pixels down.</param>
    /// <returns>The mapping.</returns>
    public static Geometry Affine(int height, int width, double degrees = 0, double scale = 1, double shearDegrees = 0, double moveX = 0, double moveY = 0) {
        double angle = -degrees * Math.PI / 180, slant = Math.Tan(shearDegrees * Math.PI / 180);
        double cosine = Math.Cos(angle) * scale, sine = Math.Sin(angle) * scale, centerX = width / 2.0, centerY = height / 2.0;
        // Forward: center to origin, slant, turn and scale, back to the center, move.
        double a = cosine, b = cosine * slant - sine, c = sine, d = sine * slant + cosine;
        double[] forward = [a, b, centerX + moveX - a * centerX - b * centerY, c, d, centerY + moveY - c * centerX - d * centerY, 0, 0, 1];
        return new Geometry(Invert(forward), height, width);
    }

    /// <summary>Moves the four corners of the image to new places.</summary>
    /// <param name="height">Height of the image.</param>
    /// <param name="width">Width of the image.</param>
    /// <param name="corners">New x and y of the top left, top right, bottom right and bottom left corner.</param>
    /// <returns>The mapping.</returns>
    public static Geometry Perspective(int height, int width, double[] corners) {
        double[] source = [0, 0, width, 0, width, height, 0, height];
        // Eight equations for the eight unknown entries of the matrix from new to old places.
        double[,] equations = new double[8, 9];
        for (int corner = 0; corner < 4; corner++) {
            double x = corners[2 * corner], y = corners[2 * corner + 1];
            for (int axis = 0; axis < 2; axis++) {
                double wanted = source[2 * corner + axis];
                double[] row = axis is 0 ? [x, y, 1, 0, 0, 0, -x * wanted, -y * wanted, wanted] : [0, 0, 0, x, y, 1, -x * wanted, -y * wanted, wanted];
                for (int i = 0; i < 9; i++) {
                    equations[2 * corner + axis, i] = row[i];
                }
            }
        }
        for (int step = 0; step < 8; step++) {
            int pivot = Enumerable.Range(step, 8 - step).MaxBy(row => Math.Abs(equations[row, step]));
            for (int i = 0; i < 9; i++) {
                (equations[step, i], equations[pivot, i]) = (equations[pivot, i], equations[step, i]);
            }
            for (int row = 0; row < 8; row++) {
                double factor = row == step ? 0 : equations[row, step] / equations[step, step];
                for (int i = step; i < 9 && factor is not 0; i++) {
                    equations[row, i] -= factor * equations[step, i];
                }
            }
        }
        double[] matrix = [.. Enumerable.Range(0, 8).Select(i => equations[i, 8] / equations[i, i]), 1];
        return new Geometry(matrix, height, width);
    }

    /// <summary>Makes the new image. Shrinking averages pixels, so fine patterns do not flicker.</summary>
    /// <param name="image">Tensor shaped [channels, height, width].</param>
    /// <param name="fill">Value for places outside the old image.</param>
    /// <returns>Tensor shaped [channels, Height, Width].</returns>
    public Tensor Apply(Tensor image, float fill = 0) {
        int height = image.Size(1), width = image.Size(2);
        if (toSource is [_, 0, _, 0, _, _, 0, 0, _]) {
            // Without turning, rows and columns can be handled one after the other.
            Tensor shifted = fill is 0 ? image : image - fill;
            shifted = shifted.MatMul(AxisWeights(width, Width, toSource[0], toSource[2]).T);
            shifted = AxisWeights(height, Height, toSource[4], toSource[5]).MatMul(shifted);
            return fill is 0 ? shifted : shifted + fill;
        }
        int channels = image.Size(0);
        float[] source = image.ToArray(), output = new float[channels * Height * Width];
        for (int y = 0; y < Height; y++) {
            for (int x = 0; x < Width; x++) {
                (double sourceX, double sourceY) = Transform(toSource, x + 0.5, y + 0.5);
                bool inside = sourceX >= 0 && sourceX <= width && sourceY >= 0 && sourceY <= height;
                double column = Math.Clamp(sourceX - 0.5, 0, width - 1), row = Math.Clamp(sourceY - 0.5, 0, height - 1);
                int left = inside ? (int) column : 0, top = inside ? (int) row : 0, right = Math.Min(left + 1, width - 1), bottom = Math.Min(top + 1, height - 1);
                float alongX = (float) (column - left), alongY = (float) (row - top);
                for (int channel = 0; channel < channels; channel++) {
                    int offset = channel * height * width;
                    float upper = source[offset + top * width + left] * (1 - alongX) + source[offset + top * width + right] * alongX;
                    float lower = source[offset + bottom * width + left] * (1 - alongX) + source[offset + bottom * width + right] * alongX;
                    output[(channel * Height + y) * Width + x] = inside ? upper * (1 - alongY) + lower * alongY : fill;
                }
            }
        }
        return Tensor.FromArray(output, channels, Height, Width);
    }

    /// <summary>Makes the new mask. Classes are copied and never blended.</summary>
    /// <param name="mask">Class of each pixel, [height, width].</param>
    /// <param name="fill">Class for places outside the old mask.</param>
    /// <returns>Tensor shaped [Height, Width].</returns>
    public Tensor ApplyToMask(Tensor mask, float fill = 0) {
        int height = mask.Size(0), width = mask.Size(1);
        float[] source = mask.ToArray(), output = new float[Height * Width];
        for (int y = 0; y < Height; y++) {
            for (int x = 0; x < Width; x++) {
                (double sourceX, double sourceY) = Transform(toSource, x + 0.5, y + 0.5);
                bool inside = sourceX >= 0 && sourceX < width && sourceY >= 0 && sourceY < height;
                output[y * Width + x] = inside ? source[(int) sourceY * width + (int) sourceX] : fill;
            }
        }
        return Tensor.FromArray(output, Height, Width);
    }

    /// <summary>Moves boxes and cuts them off at the edge of the new image.</summary>
    /// <param name="boxes">Left, top, right and bottom of each box in pixels, [boxes, 4].</param>
    /// <param name="smallestShare">Boxes that keep less of their area than this are dropped.</param>
    /// <returns>The remaining boxes, and the old row of each.</returns>
    public (Tensor Boxes, int[] Kept) ApplyToBoxes(Tensor boxes, double smallestShare = 0.1) {
        double[] forward = Invert(toSource);
        float[] old = boxes.ToArray();
        List<float> moved = [];
        List<int> kept = [];
        for (int box = 0; box < boxes.Size(0); box++) {
            double x1 = old[4 * box], y1 = old[4 * box + 1], x2 = old[4 * box + 2], y2 = old[4 * box + 3];
            (double X, double Y)[] corners = [Transform(forward, x1, y1), Transform(forward, x2, y1), Transform(forward, x2, y2), Transform(forward, x1, y2)];
            double left = corners.Min(corner => corner.X), right = corners.Max(corner => corner.X), top = corners.Min(corner => corner.Y), bottom = corners.Max(corner => corner.Y);
            double area = (right - left) * (bottom - top);
            left = Math.Clamp(left, 0, Width);
            right = Math.Clamp(right, 0, Width);
            top = Math.Clamp(top, 0, Height);
            bottom = Math.Clamp(bottom, 0, Height);
            double remaining = (right - left) * (bottom - top);
            if (remaining > 0 && remaining >= smallestShare * area) {
                moved.AddRange([(float) left, (float) top, (float) right, (float) bottom]);
                kept.Add(box);
            }
        }
        return (Tensor.FromArray([.. moved], kept.Count, 4), [.. kept]);
    }

    /// <summary>How much each old position adds to each new one, along one axis.</summary>
    static Tensor AxisWeights(int oldSize, int newSize, double scale, double offset) {
        float[] weights = new float[newSize * oldSize];
        double reach = Math.Max(1, Math.Abs(scale));                     // shrinking looks at more pixels
        for (int i = 0; i < newSize; i++) {
            double center = scale * (i + 0.5) + offset;
            if (center < 0 || center > oldSize) {
                continue;
            }
            int first = Math.Max(0, (int) Math.Floor(center - 0.5 - reach)), last = Math.Min(oldSize - 1, (int) Math.Ceiling(center - 0.5 + reach));
            double total = 0;
            for (int pixel = first; pixel <= last; pixel++) {
                total += Math.Max(0, 1 - Math.Abs(pixel + 0.5 - center) / reach);
            }
            for (int pixel = first; pixel <= last; pixel++) {
                weights[i * oldSize + pixel] = (float) (Math.Max(0, 1 - Math.Abs(pixel + 0.5 - center) / reach) / total);
            }
        }
        return Tensor.FromArray(weights, newSize, oldSize);
    }

    static (double X, double Y) Transform(double[] m, double x, double y) {
        double depth = m[6] * x + m[7] * y + m[8];
        return ((m[0] * x + m[1] * y + m[2]) / depth, (m[3] * x + m[4] * y + m[5]) / depth);
    }

    static double[] Invert(double[] m) {
        double a = m[4] * m[8] - m[5] * m[7], b = m[5] * m[6] - m[3] * m[8], c = m[3] * m[7] - m[4] * m[6];
        double determinant = m[0] * a + m[1] * b + m[2] * c;
        double[] cofactors = [a, m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4], b, m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
                              c, m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]];
        return Array.ConvertAll(cofactors, value => value / determinant);
    }
}
