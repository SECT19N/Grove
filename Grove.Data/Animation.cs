using Grove.Core;

namespace Grove.Data;

/// <summary>Moving pictures without sound, as <see cref="ImageFile.ReadAnimation"/> reads them from GIF, PNG and WebP files.</summary>
/// <remarks>Use it for short clips, for example with <c>Conv3D</c>, which expects the channels before the frames: <c>Frames.Permute(1, 0, 2, 3)</c>. For the first picture alone, use <see cref="ImageFile.Read"/>. More in the <see href="https://sect19n.github.io/Grove/guides/images.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="Animation" /></example>
/// <param name="Frames">The chosen pictures, [frames, channels, height, width] with values from 0 to 1. Each is the whole picture, also if the file holds only the part that changed.</param>
/// <param name="Seconds">How long each of these pictures is shown, as the file says. Browsers show pictures with less than 0.02 seconds for 0.1 seconds.</param>
/// <param name="Total">Number of pictures in the file, also those that were not chosen.</param>
/// <param name="Plays">How often the animation is shown, or 0 if it never ends.</param>
public sealed record Animation(Tensor Frames, float[] Seconds, int Total, int Plays);

/// <summary>Which pictures of an animation are wanted.</summary>
readonly record struct FrameChoice(int Start, int? Count, int Every);

/// <summary>The picture that an animation shows at the moment. Each frame changes a part of it.</summary>
sealed class FrameCanvas(int height, int width) {
    /// <summary>Red, green, blue and opacity of each pixel. Everything is see-through at the start.</summary>
    private readonly float[] pixels = new float[checked(height * width * 4)];

    public int Height => height;

    public int Width => width;

    /// <summary>Puts a frame on the picture. Parts outside are cut off.</summary>
    /// <param name="part">The frame with 1, 3 or 4 channels.</param>
    /// <param name="top">First row.</param>
    /// <param name="left">First column.</param>
    /// <param name="replace">True to replace what was there, also where the frame is see-through.</param>
    public void Place(Pixels part, int top, int left, bool replace = false) {
        int rows = Math.Min(part.Height, height - top), columns = Math.Min(part.Width, width - left), channels = part.Channels;
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < columns; x++) {
                ReadOnlySpan<float> source = part.Values.AsSpan((y * part.Width + x) * channels, channels);
                Span<float> target = pixels.AsSpan(((top + y) * width + left + x) * 4, 4);
                float opacity = channels is 4 ? source[3] : 1;
                if (replace || opacity is 1) {
                    target[0] = source[0];
                    target[1] = channels is 1 ? source[0] : source[1];
                    target[2] = channels is 1 ? source[0] : source[2];
                    target[3] = opacity;
                } else if (opacity > 0) {
                    float below = target[3] * (1 - opacity), both = opacity + below;
                    for (int channel = 0; channel < 3; channel++) {
                        target[channel] = (source[channel] * opacity + target[channel] * below) / both;
                    }
                    target[3] = both;
                }
            }
        }
    }

    /// <summary>Makes a part see-through.</summary>
    public void Clear(int top, int left, int rows, int columns) => ForEachRow(top, left, rows, columns, (start, length, _) => pixels.AsSpan(start, length).Clear());

    /// <summary>Copies a part, so that it can be put back later.</summary>
    public float[] Save(int top, int left, int rows, int columns) {
        float[] saved = new float[Math.Max(0, Math.Min(rows, height - top)) * Math.Max(0, Math.Min(columns, width - left)) * 4];
        ForEachRow(top, left, rows, columns, (start, length, row) => pixels.AsSpan(start, length).CopyTo(saved.AsSpan(row * length)));
        return saved;
    }

    /// <summary>Puts back what <see cref="Save"/> copied from the same place.</summary>
    public void Restore(float[] saved, int top, int left, int rows, int columns)
        => ForEachRow(top, left, rows, columns, (start, length, row) => saved.AsSpan(row * length, length).CopyTo(pixels.AsSpan(start)));

    private void ForEachRow(int top, int left, int rows, int columns, Action<int, int, int> action) {
        int length = Math.Min(columns, width - left) * 4;
        for (int row = 0; row < Math.Min(rows, height - top) && length > 0; row++) {
            action(((top + row) * width + left) * 4, length, row);
        }
    }

    /// <summary>Writes the picture as [channels, height, width].</summary>
    /// <returns>True if no pixel is see-through.</returns>
    public bool CopyTo(Span<float> output, int channels) {
        int area = height * width;
        bool isOpaque = true;
        for (int i = 0; i < area; i++) {
            ReadOnlySpan<float> pixel = pixels.AsSpan(i * 4, 4);
            isOpaque &= pixel[3] is 1;
            if (channels is 1) {
                output[i] = ImageFile.Gray(pixel[0], pixel[1], pixel[2]);
                continue;
            }
            for (int channel = 0; channel < channels; channel++) {
                output[channel * area + i] = pixel[channel];
            }
        }
        return isOpaque;
    }

    /// <summary>The picture with 3 channels, or 4 if any pixel is see-through.</summary>
    public Pixels ToPixels() {
        for (int i = 3; i < pixels.Length; i += 4) {
            if (pixels[i] is not 1) {
                return new Pixels(pixels, 4, height, width);
            }
        }
        float[] colors = new float[height * width * 3];
        for (int i = 0; i < height * width; i++) {
            pixels.AsSpan(i * 4, 3).CopyTo(colors.AsSpan(i * 3));
        }
        return new Pixels(colors, 3, height, width);
    }
}

/// <summary>Collects the wanted pictures of an animation.</summary>
sealed class FrameCollector {
    private readonly FrameChoice choice;
    private readonly int total;
    private readonly int height;
    private readonly int width;
    private readonly int? channels;
    private readonly float[] output;
    private readonly float[] seconds;
    private int found;
    private bool isOpaque = true;

    /// <summary>Checks that the wanted pictures exist and are not too many for the memory.</summary>
    /// <param name="choice">The wanted pictures.</param>
    /// <param name="total">Number of pictures in the file.</param>
    /// <param name="height">Rows of the whole picture.</param>
    /// <param name="width">Columns of the whole picture.</param>
    /// <param name="channels">1, 3, 4 or null for 3, or 4 if any pixel is see-through.</param>
    public FrameCollector(FrameChoice choice, int total, int height, int width, int? channels) {
        if (choice.Start >= total) {
            throw new InvalidDataException($"The animation has {total} frames, so it cannot be read from frame {choice.Start}. The first one is 0.");
        }
        ImageFile.CheckSize(width, height);
        int wanted = (int) Math.Min(((long) total - choice.Start + choice.Every - 1) / choice.Every, choice.Count ?? int.MaxValue);
        if ((long) wanted * height * width > ImageFile.MostPixels) {
            throw new InvalidDataException($"{wanted} frames of {width} by {height} pixels are more than ImageFile.MostPixels allows ({ImageFile.MostPixels}). "
                                           + $"The file has {total} frames. Read fewer at a time with start, count and every, or set the limit higher.");
        }
        (this.choice, this.total, this.height, this.width, this.channels) = (choice, total, height, width, channels);
        output = new float[checked(wanted * (channels ?? 4) * height * width)];
        seconds = new float[wanted];
    }

    /// <summary>True if no later picture is wanted.</summary>
    public bool IsComplete => found == seconds.Length;

    /// <summary>Keeps the picture if it is a wanted one.</summary>
    public void Add(int index, FrameCanvas canvas, float shown) {
        if (IsComplete || index != choice.Start + (long) found * choice.Every) {
            return;
        }
        int size = output.Length / seconds.Length;
        isOpaque &= canvas.CopyTo(output.AsSpan(found * size, size), channels ?? 4);
        seconds[found++] = shown;
    }

    /// <summary>Puts the pictures together.</summary>
    public Animation Finish(int plays) {
        if (!IsComplete) {
            throw new InvalidDataException("The animation ends too early.");
        }
        int kept = channels ?? (isOpaque ? 3 : 4);
        float[] values = output;
        if (channels is null && isOpaque) {
            // The opacity is the same everywhere, so it is left out.
            int colors = 3 * height * width;
            values = new float[seconds.Length * colors];
            for (int i = 0; i < seconds.Length; i++) {
                output.AsSpan(i * 4 * height * width, colors).CopyTo(values.AsSpan(i * colors));
            }
        }
        return new Animation(Tensor.FromArray(values, seconds.Length, kept, height, width), seconds, total, plays);
    }
}
