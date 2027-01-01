using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;
using Grove.Core;
using Grove.Data;

namespace Grove.Reports;

/// <summary>One line or group of points.</summary>
/// <param name="Name">Name for the legend.</param>
/// <param name="X">Horizontal positions.</param>
/// <param name="Y">Vertical positions, one for each X. Undefined values leave a gap.</param>
public sealed record Series(string Name, IReadOnlyList<double> X, IReadOnlyList<double> Y) {
    /// <summary>Uses 1, 2, 3 and so on as horizontal positions.</summary>
    /// <param name="name">Name for the legend.</param>
    /// <param name="values">The values.</param>
    public Series(string name, IReadOnlyList<double> values) : this(name, [.. Enumerable.Range(1, values.Count).Select(i => (double) i)], values) { }
}

/// <summary>A chart as an SVG picture. Browsers, editors and office programs can show the saved file. It fits light and dark pages.</summary>
/// <remarks>Use it for your own numbers. <see cref="HtmlReport"/> already draws those of a training run. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="Chart" /></example>
public sealed class Chart {
    const int Width = 640, Height = 320, Left = 62, Right = 62, Top = 58, Bottom = 44;
    const int MostSeries = 8;
    const int MostPoints = 500;

    /// <summary>Steps of the color scale from low to high.</summary>
    const int ColorSteps = 13;

    /// <summary>Colors for light and dark pages. The order of the series colors keeps neighbours apart for color-blind readers.</summary>
    internal const string Style = """
        .grove{color-scheme:light;--surface:#fff;--page:#f9f9f9;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--good:#0aac23;--bad:#dc3c3d;
        --s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
        --q0:#cce3fd;--q1:#b6d5f8;--q2:#9dc8f7;--q3:#84b9f3;--q4:#6aabf1;--q5:#519ced;--q6:#338ced;--q7:#257de0;--q8:#2370cd;--q9:#1b64be;--q10:#1757ac;--q11:#0f4a96;--q12:#0e3d7e;--low:#191919;--high:#fff}
        @media (prefers-color-scheme:dark){.grove{color-scheme:dark;--surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;
        --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;
        --q0:#0e3d7e;--q1:#0f4a96;--q2:#1757ac;--q3:#1b64be;--q4:#2370cd;--q5:#257de0;--q6:#338ced;--q7:#519ced;--q8:#6aabf1;--q9:#84b9f3;--q10:#9dc8f7;--q11:#b6d5f8;--q12:#cce3fd;--low:#fff;--high:#191919}}
        svg.grove{background:var(--surface);font:12px system-ui,-apple-system,"Segoe UI",sans-serif}
        svg.grove text{fill:var(--ink2);font-variant-numeric:tabular-nums}svg.grove text.t{fill:var(--ink);font-size:14px;font-weight:600}svg.grove text.v{fill:var(--ink)}
        svg.grove .g{stroke:var(--grid)}svg.grove .a{stroke:var(--axis)}svg.grove .l{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}svg.grove .d{stroke:var(--surface);stroke-width:2}
        """;

    private readonly string body;
    private readonly int width;
    private readonly int height;

    private Chart(string title, StringBuilder body, int width, int height, string[][] table) {
        Title = title;
        this.body = body.ToString();
        this.width = width;
        this.height = height;
        Table = table;
    }

    /// <summary>Heading of the chart.</summary>
    public string Title { get; }

    /// <summary>The shown numbers as text. The first row holds the column names. Empty for pictures.</summary>
    public IReadOnlyList<string[]> Table { get; }

    /// <summary>Lines over a common axis, such as the loss per epoch.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="xLabel">Name of the horizontal axis.</param>
    /// <param name="series">Up to eight lines.</param>
    /// <param name="logX">Equal steps along the horizontal axis multiply the value. Leaves out values that are not above 0.</param>
    /// <param name="logY">The same for the vertical axis.</param>
    /// <param name="mark">A value on the horizontal axis to point out, or null.</param>
    /// <returns>The chart.</returns>
    public static Chart Lines(string title, string xLabel, IReadOnlyList<Series> series, bool logX = false, bool logY = false, double? mark = null) {
        Check(series);
        double[] places = Thin([.. series.SelectMany(line => line.X).Where(x => IsUsable(x, logX)).Distinct().Order()], logX);
        double?[][] values = [.. series.Select(line => {
            Dictionary<double, double> byPlace = [];
            for (int i = 0; i < line.X.Count; i++) {
                byPlace[line.X[i]] = line.Y[i];
            }
            return (double?[]) [.. places.Select(x => byPlace.TryGetValue(x, out double y) && IsUsable(y, logY) ? y : (double?) null)];
        })];
        double[] all = [.. values.SelectMany(line => line).OfType<double>()];
        Axis x = new(places, logX, Left, Width - Right, tight: true), y = new(all, logY, Height - Bottom, Top);
        StringBuilder svg = Frame(title, xLabel, x, y, series);
        if (mark is double marked) {
            svg.Append(Text($"<line x1='{x.At(marked):F1}' x2='{x.At(marked):F1}' y1='{Top}' y2='{Height - Bottom}' stroke='var(--ink2)' stroke-width='1.5' stroke-dasharray='6 4'/>"))
               .Append(Text($"<text class='v' x='{x.At(marked) + 5:F1}' y='{Top + 10}'>{Number(marked)}</text>"));
        }
        List<double> taken = [];
        for (int line = 0; line < series.Count; line++) {
            StringBuilder path = new();
            bool open = false;
            int last = -1;
            for (int i = 0; i < places.Length; i++) {
                if (values[line][i] is double value) {
                    path.Append(Text($"{(open ? 'L' : 'M')}{x.At(places[i]):F1} {y.At(value):F1}"));
                    last = i;
                }
                open = values[line][i] is not null;
            }
            if (last < 0) {
                continue;
            }
            double endX = x.At(places[last]), endY = y.At(values[line][last]!.Value);
            svg.Append($"<path class='l' stroke='var(--s{line + 1})' d='{path}'/>").Append(Text($"<circle class='d' cx='{endX:F1}' cy='{endY:F1}' r='4' fill='var(--s{line + 1})'/>"));
            if (taken.TrueForAll(other => Math.Abs(other - endY) >= 14)) {                // labels never overlap. The table has all values.
                svg.Append(Text($"<text class='v' x='{endX + 9:F1}' y='{endY + 4:F1}'>{Number(values[line][last]!.Value)}</text>"));
                taken.Add(endY);
            }
        }
        string points = JsonSerializer.Serialize(new {
            top = Top, bottom = Height - Bottom, label = xLabel, x = places.Select(place => Math.Round(x.At(place), 1)), at = places.Select(Number),
            series = series.Select((line, i) => new {
                name = line.Name,
                y = values[i].Select(value => value is double number ? Math.Round(y.At(number), 1) : (double?) null),
                text = values[i].Select(value => value is double number ? Number(number) : "")
            })
        }, JsonSettings.Plain);
        svg.Append($"<g class='points' data-points='{Escape(points)}'/>");
        return new Chart(title, svg, Width, Height, [[xLabel, .. series.Select(line => line.Name)],
            .. places.Select((place, i) => (string[]) [Number(place), .. values.Select(line => line[i] is double value ? Number(value) : "")])]);
    }

    /// <summary>Points, such as predictions against true values. More than three groups are hard to tell apart.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="xLabel">Name of the horizontal axis.</param>
    /// <param name="yLabel">Name of the vertical axis.</param>
    /// <param name="series">Up to eight groups of points.</param>
    /// <returns>The chart.</returns>
    public static Chart Scatter(string title, string xLabel, string yLabel, IReadOnlyList<Series> series) {
        Check(series);
        Axis x = new([.. series.SelectMany(group => group.X).Where(double.IsFinite)], false, Left, Width - Right);
        Axis y = new([.. series.SelectMany(group => group.Y).Where(double.IsFinite)], false, Height - Bottom, Top);
        StringBuilder svg = Frame(title, xLabel, x, y, series, yLabel);
        List<string[]> table = [["group", xLabel, yLabel]];
        for (int group = 0; group < series.Count; group++) {
            for (int i = 0; i < series[group].X.Count; i++) {
                (double px, double py) = (series[group].X[i], series[group].Y[i]);
                if (double.IsFinite(px) && double.IsFinite(py)) {
                    svg.Append(Text($"<circle class='d m' cx='{x.At(px):F1}' cy='{y.At(py):F1}' r='4' fill='var(--s{group + 1})'>"))
                       .Append($"<title>{Escape($"{series[group].Name}: {Number(px)}, {Number(py)}")}</title></circle>");
                    table.Add([series[group].Name, Number(px), Number(py)]);
                }
            }
        }
        return new Chart(title, svg, Width, Height, [.. table]);
    }

    /// <summary>One bar per name, such as the number of images per class.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="names">Names of the bars.</param>
    /// <param name="values">Length of each bar.</param>
    /// <returns>The chart.</returns>
    public static Chart Bars(string title, IReadOnlyList<string> names, IReadOnlyList<double> values) {
        if (names.Count != values.Count || names.Count is 0) {
            throw new ArgumentException($"There are {names.Count} names for {values.Count} values.", nameof(names));
        }
        const int Row = 26, Start = 40;
        int height = Start + Row * names.Count + 10;
        double nameWidth = Math.Min(220, names.Max(Measure) + 24);
        Axis x = new([0, .. values.Where(double.IsFinite)], false, nameWidth, Width - Right);
        StringBuilder svg = Heading(title);
        for (int i = 0; i < names.Count; i++) {
            double from = x.At(0), to = double.IsFinite(values[i]) ? x.At(values[i]) : from, center = Start + Row * i + Row / 2.0;
            double round = Math.Min(4, Math.Abs(to - from)) * Math.Sign(to - from);
            svg.Append(Text($"<path class='m' fill='var(--s1)' d='M{from:F1} {center - 9:F1}H{to - round:F1}Q{to:F1} {center - 9:F1} {to:F1} {center - 9 + Math.Abs(round):F1}V{center + 9 - Math.Abs(round):F1}Q{to:F1} {center + 9:F1} {to - round:F1} {center + 9:F1}H{from:F1}Z'>"))
               .Append($"<title>{Escape($"{names[i]}: {Number(values[i])}")}</title></path>")
               .Append(Text($"<text x='{nameWidth - 10:F1}' y='{center + 4:F1}' text-anchor='end'>{Escape(Shorten(names[i], 30))}</text>"))
               .Append(Text($"<text class='v' x='{Math.Max(from, to) + 6:F1}' y='{center + 4:F1}'>{Number(values[i])}</text>"));
        }
        svg.Append(Text($"<line class='a' x1='{x.At(0):F1}' x2='{x.At(0):F1}' y1='{Start}' y2='{height - 10}'/>"));
        return new Chart(title, svg, Width, height, [["name", "value"], .. names.Select((name, i) => (string[]) [name, Number(values[i])])]);
    }

    /// <summary>How often values of each size occur.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="xLabel">Name of the values.</param>
    /// <param name="values">All values. Infinite and undefined ones are left out.</param>
    /// <param name="bins">Number of columns.</param>
    /// <returns>The chart.</returns>
    public static Chart Histogram(string title, string xLabel, IEnumerable<double> values, int bins = 30) {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bins);
        double[] finite = [.. values.Where(double.IsFinite)];
        if (finite.Length is 0) {
            throw new ArgumentException("There are no values to count.", nameof(values));
        }
        double low = finite.Min(), high = finite.Max(), step = high > low ? (high - low) / bins : 1;
        int[] counts = new int[bins];
        foreach (double value in finite) {
            counts[Math.Min(bins - 1, (int) ((value - low) / step))]++;
        }
        Axis x = new([low, low + bins * step], false, Left, Width - Right, tight: true), y = new([0, counts.Max()], false, Height - Bottom, Top);
        StringBuilder svg = Frame(title, xLabel, x, y, []);
        string Range(int bin) => $"{Number(low + bin * step)} to {Number(low + (bin + 1) * step)}";
        for (int bin = 0; bin < bins; bin++) {
            double from = x.At(low + bin * step) + 1, to = x.At(low + (bin + 1) * step) - 1, top = y.At(counts[bin]), round = Math.Min(4, y.At(0) - top);
            svg.Append(Text($"<path class='m' fill='var(--s1)' d='M{from:F1} {y.At(0):F1}V{top + round:F1}Q{from:F1} {top:F1} {from + round:F1} {top:F1}H{to - round:F1}Q{to:F1} {top:F1} {to:F1} {top + round:F1}V{y.At(0):F1}Z'>"))
               .Append($"<title>{Escape($"{Range(bin)}: {counts[bin]}")}</title></path>");
        }
        return new Chart(title, svg, Width, Height, [[xLabel, "count"], .. counts.Select((count, bin) => (string[]) [Range(bin), Number(count)])]);
    }

    /// <summary>A table of colored cells, such as a confusion matrix. Stronger color means a larger value.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="rows">Row names.</param>
    /// <param name="columns">Column names.</param>
    /// <param name="values">Value of each cell, [rows, columns]. Undefined values leave the cell empty.</param>
    /// <param name="rowLabel">What the rows are.</param>
    /// <param name="columnLabel">What the columns are.</param>
    /// <param name="strength">What the color shows, if it is not the value itself. Same shape as the values.</param>
    /// <param name="logColor">Equal color steps multiply the value. For values of very different size.</param>
    /// <returns>The chart.</returns>
    public static Chart HeatMap(string title, IReadOnlyList<string> rows, IReadOnlyList<string> columns, double[,] values, string rowLabel = "", string columnLabel = "",
                                double[,]? strength = null, bool logColor = false) {
        if (values.GetLength(0) != rows.Count || values.GetLength(1) != columns.Count || rows.Count is 0 || columns.Count is 0) {
            throw new ArgumentException($"The values are [{values.GetLength(0)}, {values.GetLength(1)}], but there are {rows.Count} row and {columns.Count} column names.", nameof(values));
        }
        strength ??= values;
        double names = Math.Min(200, rows.Max(name => Measure(Shorten(name, 28))) + 16), start = names + (rowLabel.Length > 0 ? 20 : 4);
        double cellWidth = Math.Clamp((Width - 12 - start) / columns.Count, 3, 64), cellHeight = Math.Clamp(420.0 / rows.Count, 14, 40);
        const int CellsTop = 66;
        int width = (int) Math.Max(Width, start + cellWidth * columns.Count + 12), height = (int) (CellsTop + cellHeight * rows.Count + 48);
        double[] finite = [.. strength.Cast<double>().Where(value => IsUsable(value, logColor))];
        double low = finite.Length > 0 ? finite.Min() : 0, high = finite.Length > 0 ? finite.Max() : 1;
        low = logColor ? low : Math.Min(0, low);
        StringBuilder svg = Heading(title);
        double gap = cellWidth > 10 ? 1 : 0;
        bool showNumbers = values.Cast<double>().All(value => Measure(Number(value)) + 6 < cellWidth);
        List<string[]> table = [[rowLabel.Length > 0 ? rowLabel : "row", .. columns]];
        for (int row = 0; row < rows.Count; row++) {
            double y = CellsTop + row * cellHeight;
            svg.Append(Text($"<text x='{start - 8:F1}' y='{y + cellHeight / 2 + 4:F1}' text-anchor='end'>{Escape(Shorten(rows[row], 28))}</text>"));
            for (int column = 0; column < columns.Count; column++) {
                double x = start + column * cellWidth;
                int step = ColorOf(strength[row, column], low, high, logColor);
                svg.Append(Text($"<rect class='m' x='{x + gap:F1}' y='{y + 1:F1}' width='{cellWidth - 2 * gap:F1}' height='{cellHeight - 2:F1}' rx='{2 * gap}' fill='{(step < 0 ? "var(--grid)" : $"var(--q{step})")}'>"))
                   .Append($"<title>{Escape($"{rows[row]}, {columns[column]}: {Number(values[row, column])}")}</title></rect>");
                if (showNumbers && double.IsFinite(values[row, column])) {
                    svg.Append(Text($"<text x='{x + cellWidth / 2:F1}' y='{y + cellHeight / 2 + 4:F1}' text-anchor='middle' pointer-events='none' style='fill:var(--{(step < 6 ? "low" : "high")})'>{Number(values[row, column])}</text>"));
                }
            }
            table.Add([rows[row], .. Enumerable.Range(0, columns.Count).Select(column => Number(values[row, column]))]);
        }
        int every = (int) Math.Ceiling(columns.Max(name => Measure(Shorten(name, 14)) + 8) / cellWidth);
        for (int column = 0; column < columns.Count; column += every) {
            svg.Append(Text($"<text x='{start + (column + 0.5) * cellWidth:F1}' y='{CellsTop - 6}' text-anchor='middle'>{Escape(Shorten(columns[column], 14))}</text>"));
        }
        double middle = CellsTop + cellHeight * rows.Count / 2;
        svg.Append(Text($"<text x='{start + cellWidth * columns.Count / 2:F1}' y='{CellsTop - 24}' text-anchor='middle'>{Escape(columnLabel)}</text>"))
           .Append(Text($"<text transform='rotate(-90 14 {middle:F1})' x='14' y='{middle:F1}' text-anchor='middle'>{Escape(rowLabel)}</text>"));
        ColorKey(svg, start, height - 34, low, high);
        return new Chart(title, svg, width, height, [.. table]);
    }

    /// <summary>Pictures side by side with a line of text below each.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="images">Images shaped [channels, height, width] with 1 or 3 channels and values from 0 to 1.</param>
    /// <param name="captions">Text below each image, or null. A line break starts a second line.</param>
    /// <param name="isRight">Adds a check mark or a cross before each caption, or null.</param>
    /// <param name="perRow">Pictures in each row. Fewer pictures are larger.</param>
    /// <returns>The chart.</returns>
    public static Chart Images(string title, IReadOnlyList<Tensor> images, IReadOnlyList<string>? captions = null, IReadOnlyList<bool>? isRight = null, int perRow = 6) {
        if (perRow is < 1 or > 12) {
            throw new ArgumentOutOfRangeException(nameof(perRow), perRow, "Use 1 to 12 pictures per row.");
        }
        if ((captions is not null && captions.Count != images.Count) || (isRight is not null && isRight.Count != images.Count)) {
            throw new ArgumentException($"Give one caption and one mark for each of the {images.Count} images.", nameof(captions));
        }
        int cell = (Width - 16) / perRow, side = cell - 12, letters = 96 / perRow;
        int rowHeight = side + (captions?.Any(caption => caption.Contains('\n')) is true ? 41 : 26);
        StringBuilder svg = Heading(title);
        for (int i = 0; i < images.Count; i++) {
            int x = 8 + i % perRow * cell, y = 36 + i / perRow * rowHeight;
            string mark = isRight is null ? "" : isRight[i] ? "<tspan style='fill:var(--good)'>✓</tspan> " : "<tspan style='fill:var(--bad)'>✗</tspan> ", caption = captions?[i] ?? "";
            string[] lines = caption.Split('\n', 2);
            svg.Append($"<image class='m' x='{x}' y='{y}' width='{side}' height='{side}' style='image-rendering:{(images[i].Size(2) < side ? "pixelated" : "auto")}' href='data:image/png;base64,{Convert.ToBase64String(ImageFile.EncodePng(images[i]))}'><title>{Escape(caption)}</title></image>")
               .Append($"<text x='{x}' y='{y + side + 15}'>{mark}{Escape(Shorten(lines[0], isRight is null ? letters : letters - 2))}</text>");
            if (lines.Length > 1) {
                svg.Append($"<text x='{x}' y='{y + side + 30}'>{Escape(Shorten(lines[1], letters))}</text>");
            }
        }
        return new Chart(title, svg, Width, 36 + (images.Count + perRow - 1) / perRow * rowHeight + 6, []);
    }

    /// <summary>The colors of the charts, as red, green and blue.</summary>
    static readonly (int Red, int Green, int Blue)[] AreaColors = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (242, 166, 0), (238, 127, 172), (0, 138, 23), (106, 76, 226), (236, 70, 71)];

    /// <summary>Number of different colors for areas.</summary>
    internal static int AreaColorCount => AreaColors.Length;

    /// <summary>Lays a color over areas of a picture, such as the classes of a mask or the shapes of single objects. Use the result with <see cref="Images"/> or <see cref="Frames"/>.</summary>
    /// <param name="image">Picture shaped [1 or 3, height, width] with values from 0 to 1. It becomes gray, so that the colors stand out.</param>
    /// <param name="numbers">A number per pixel, [height, width]. Each number has a color, and 0 and below have none. After eight numbers, the colors start again.</param>
    /// <param name="strength">0 shows only the picture, and 1 only the colors.</param>
    /// <returns>Picture shaped [3, height, width].</returns>
    public static Tensor Paint(Tensor image, Tensor numbers, float strength = 0.55f) {
        if (image.Rank is not 3 || image.Size(0) is not (1 or 3) || !numbers.Shape.AsSpan().SequenceEqual(image.Shape.AsSpan(1))) {
            throw new ArgumentException($"The picture must be [1 or 3, height, width] and the numbers [height, width], not [{string.Join(", ", image.Shape)}] and [{string.Join(", ", numbers.Shape)}].", nameof(numbers));
        }
        int channels = image.Size(0), area = numbers.Size(0) * numbers.Size(1);
        float[] pixels = image.ToArray(), marks = numbers.ToArray(), painted = new float[3 * area];
        for (int i = 0; i < area; i++) {
            float gray = channels is 1 ? pixels[i] : 0.299f * pixels[i] + 0.587f * pixels[area + i] + 0.114f * pixels[2 * area + i];
            int index = (int) marks[i];
            (int red, int green, int blue) = index > 0 ? AreaColors[(index - 1) % AreaColors.Length] : default;
            float own = index > 0 ? strength : 0;
            painted[i] = gray + own * (red / 255f - gray);
            painted[area + i] = gray + own * (green / 255f - gray);
            painted[2 * area + i] = gray + own * (blue / 255f - gray);
        }
        return Tensor.FromArray(painted, 3, image.Size(1), image.Size(2));
    }

    /// <summary>Pictures with frames around objects.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="images">Images shaped [channels, height, width] with 1 or 3 channels and values from 0 to 1.</param>
    /// <param name="frames">For each image: left, top, right and bottom in pixels, a short name, and the number of the class, which decides the color. A class of -1 gives a dashed gray frame.</param>
    /// <param name="perRow">Pictures in each row. Fewer pictures are larger.</param>
    /// <returns>The chart.</returns>
    public static Chart Frames(string title, IReadOnlyList<Tensor> images, IReadOnlyList<IReadOnlyList<(float[] Box, string Name, int Class)>> frames, int perRow = 3) {
        if (frames.Count != images.Count) {
            throw new ArgumentException($"Give one list of frames for each of the {images.Count} images.", nameof(frames));
        }
        if (perRow is < 1 or > 12) {
            throw new ArgumentOutOfRangeException(nameof(perRow), perRow, "Use 1 to 12 pictures per row.");
        }
        int cell = (Width - 16) / perRow, side = cell - 12, bottom = 36;
        StringBuilder svg = Heading(title);
        for (int start = 0; start < images.Count; start += perRow) {
            int rowHeight = 0;
            for (int i = start; i < Math.Min(images.Count, start + perRow); i++) {
                int x = 8 + (i - start) * cell;
                double scale = (double) side / images[i].Size(2), height = images[i].Size(1) * scale;
                rowHeight = Math.Max(rowHeight, (int) Math.Ceiling(height));
                svg.Append(Text($"<image x='{x}' y='{bottom}' width='{side}' height='{height:F1}' preserveAspectRatio='none' href='data:image/png;base64,{Convert.ToBase64String(ImageFile.EncodePng(images[i]))}'/>"));
                foreach ((float[] box, string name, int index) in frames[i]) {
                    double left = x + box[0] * scale, top = bottom + box[1] * scale;
                    string color = index < 0 ? "stroke='#fff' stroke-dasharray='4 3'" : $"stroke='var(--s{index % 8 + 1})'";
                    svg.Append(Text($"<rect class='m' x='{left:F1}' y='{top:F1}' width='{Math.Max(0, box[2] - box[0]) * scale:F1}' height='{Math.Max(0, box[3] - box[1]) * scale:F1}' fill='transparent' stroke-width='2' {color}><title>{Escape(name)}</title></rect>"));
                    if (index >= 0) {
                        svg.Append(Text($"<text x='{left + 3:F1}' y='{Math.Max(bottom + 11, top - 4):F1}' style='fill:#fff;stroke:#000;stroke-width:2.5px;paint-order:stroke;font-size:11px'>{Escape(Shorten(name, 96 / perRow))}</text>"));
                    }
                }
            }
            bottom += rowHeight + 12;
        }
        return new Chart(title, svg, Width, bottom, []);
    }

    /// <summary>A landscape seen from above, with lines of equal height, as on a hiking map.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="heights">Heights on an even grid, [rows, columns].</param>
    /// <param name="reach">The grid runs from minus this value to this value in both directions.</param>
    /// <param name="logHeight">Equal color steps multiply the height. Shows the shape near the bottom of deep valleys.</param>
    /// <returns>The chart, with a dot in the middle.</returns>
    public static Chart Contour(string title, double[,] heights, double reach = 1, bool logHeight = false) {
        (double[,] shown, double low, double high) = Scale(heights, logHeight);
        int rows = heights.GetLength(0), columns = heights.GetLength(1);
        const int Side = 420, StartX = 60, StartY = 40, ContourSteps = 12;
        double PlaceX(double column) => StartX + Side * column / (columns - 1);
        double PlaceY(double row) => StartY + Side * row / (rows - 1);
        StringBuilder svg = Heading(title);
        for (int row = 0; row + 1 < rows; row++) {
            for (int column = 0; column + 1 < columns; column++) {
                double mean = (shown[row, column] + shown[row + 1, column] + shown[row, column + 1] + shown[row + 1, column + 1]) / 4;
                // A little overlap hides the hairlines between the cells.
                svg.Append(Text($"<rect class='m' x='{PlaceX(column):F1}' y='{PlaceY(row):F1}' width='{(double) Side / (columns - 1) + 0.6:F1}' height='{(double) Side / (rows - 1) + 0.6:F1}' fill='var(--q{ColorOf(mean, 0, 1, false)})'><title>{Number(heights[row, column])}</title></rect>"));
            }
        }
        for (int level = 1; level < ContourSteps; level++) {
            StringBuilder path = new();
            for (int row = 0; row + 1 < rows; row++) {
                for (int column = 0; column + 1 < columns; column++) {
                    AddContour(path, shown, row, column, (double) level / ContourSteps, PlaceX, PlaceY);
                }
            }
            svg.Append($"<path d='{path}' fill='none' stroke='var(--surface)' stroke-opacity='0.7' pointer-events='none'/>");
        }
        svg.Append(Text($"<circle class='d' cx='{StartX + Side / 2}' cy='{StartY + Side / 2}' r='5' fill='var(--s2)'><title>trained weights</title></circle>"));
        foreach (double place in (ReadOnlySpan<double>) [-1, -0.5, 0, 0.5, 1]) {
            double offset = Side * (place + 1) / 2;
            svg.Append(Text($"<text x='{StartX + offset:F1}' y='{StartY + Side + 18}' text-anchor='middle'>{Number(place * reach)}</text><text x='{StartX - 8}' y='{StartY + offset + 4:F1}' text-anchor='end'>{Number(place * reach)}</text>"));
        }
        ColorKey(svg, StartX, StartY + Side + 32, low, high);
        return new Chart(title, svg, Width, StartY + Side + 70, GridTable(heights));
    }

    /// <summary>A landscape seen from the side.</summary>
    /// <param name="title">Heading.</param>
    /// <param name="heights">Heights on an even grid, [rows, columns].</param>
    /// <param name="logHeight">Equal steps upwards multiply the height.</param>
    /// <returns>The chart, with a dot above the middle.</returns>
    public static Chart Surface(string title, double[,] heights, bool logHeight = false) {
        (double[,] shown, double low, double high) = Scale(heights, logHeight);
        int rows = heights.GetLength(0), columns = heights.GetLength(1);
        const double Angle = 0.62, Size = 400, Tilt = 0.42, Lift = 160;
        (double X, double Y) Place(int row, int column) {
            double across = (double) column / (columns - 1) - 0.5, along = (double) row / (rows - 1) - 0.5;
            return (Width / 2.0 + Size * (across * Math.Cos(Angle) - along * Math.Sin(Angle)),
                    325 + Size * Tilt * (across * Math.Sin(Angle) + along * Math.Cos(Angle)) - Lift * shown[row, column]);
        }
        StringBuilder svg = Heading(title);
        // Far cells first, so that near ones cover them.
        foreach ((int row, int column) in Enumerable.Range(0, (rows - 1) * (columns - 1)).Select(i => (Row: i / (columns - 1), Column: i % (columns - 1)))
                     .OrderBy(cell => cell.Column * Math.Sin(Angle) / (columns - 1) + cell.Row * Math.Cos(Angle) / (rows - 1))) {
            (double X, double Y)[] corners = [Place(row, column), Place(row, column + 1), Place(row + 1, column + 1), Place(row + 1, column)];
            double mean = (shown[row, column] + shown[row + 1, column] + shown[row, column + 1] + shown[row + 1, column + 1]) / 4;
            svg.Append($"<path class='m' stroke='var(--surface)' stroke-width='0.5' fill='var(--q{ColorOf(mean, 0, 1, false)})' d='M{string.Join('L', corners.Select(corner => Text($"{corner.X:F1} {corner.Y:F1}")))}Z'><title>{Number(heights[row, column])}</title></path>");
        }
        (double dotX, double dotY) = Place(rows / 2, columns / 2);
        svg.Append(Text($"<circle class='d' cx='{dotX:F1}' cy='{dotY:F1}' r='5' fill='var(--s2)'><title>trained weights</title></circle>"));
        ColorKey(svg, 60, 456, low, high);
        return new Chart(title, svg, Width, 492, GridTable(heights));
    }

    /// <summary>Writes the picture to a file that stands on its own.</summary>
    /// <param name="path">File to create or replace, ending in .svg.</param>
    public void Save(string path) => File.WriteAllText(path, ToSvg(withStyle: true));

    /// <summary>The picture as SVG text.</summary>
    /// <returns>The text.</returns>
    public override string ToString() => ToSvg(withStyle: true);

    /// <summary>The picture, with or without the style that pages have only once.</summary>
    internal string ToSvg(bool withStyle) => $"<svg xmlns='http://www.w3.org/2000/svg' class='grove' viewBox='0 0 {width} {height}' width='{width}' role='img' aria-label='{Escape(Title)}'>"
        + $"{(withStyle ? $"<style>{Style}</style>" : "")}{body}</svg>";

    /// <summary>Text that is safe inside HTML and SVG.</summary>
    internal static string Escape(string text) => WebUtility.HtmlEncode(text);

    /// <summary>A short form of a number that people can read.</summary>
    internal static string Number(double value) {
        double size = Math.Abs(value);
        (double shown, string format, string unit) = size switch {
            0 => (value, "0", ""),
            < 0.001 => (value, "0.##E0", ""),
            < 1 => (value, "0.####", ""),
            < 100 => (value, "0.###", ""),
            < 10_000 => (value, "#,0.#", ""),
            < 1e6 => (value / 1e3, "0.#", "K"),
            < 1e9 => (value / 1e6, "0.#", "M"),
            _ => (value, "0.##E0", "")
        };
        return double.IsFinite(value) ? shown.ToString(format, CultureInfo.InvariantCulture) + unit : "–";
    }

    static string Text(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);

    static string Shorten(string text, int length) => text.Length <= length ? text : text[..(length - 1)] + "…";

    /// <summary>Rough width of a text in pixels.</summary>
    static double Measure(string text) => 6.8 * text.Length;

    static bool IsUsable(double value, bool log) => double.IsFinite(value) && (!log || value > 0);

    static void Check(IReadOnlyList<Series> series) {
        if (series.Count is 0 or > MostSeries) {
            throw new ArgumentException($"A chart shows 1 to {MostSeries} series, not {series.Count}. More colors cannot be told apart.", nameof(series));
        }
        if (series.FirstOrDefault(line => line.X.Count != line.Y.Count) is Series wrong) {
            throw new ArgumentException($"'{wrong.Name}' has {wrong.X.Count} positions for {wrong.Y.Count} values.", nameof(series));
        }
    }

    /// <summary>Leaves out points that would be closer than a pixel. The first and the last one stay.</summary>
    static double[] Thin(double[] places, bool log) {
        if (places.Length <= MostPoints) {
            return places;
        }
        double From(double value) => log ? Math.Log(value) : value;
        double step = (From(places[^1]) - From(places[0])) / MostPoints, next = From(places[0]);
        List<double> kept = [];
        foreach (double place in places) {
            if (From(place) >= next) {
                kept.Add(place);
                next = From(place) + step;
            }
        }
        if (kept[^1] != places[^1]) {
            kept.Add(places[^1]);
        }
        return [.. kept];
    }

    static StringBuilder Heading(string title) => new($"<text class='t' x='8' y='20'>{Escape(title)}</text>");

    /// <summary>Title, legend, grid and axes.</summary>
    static StringBuilder Frame(string title, string xLabel, Axis x, Axis y, IReadOnlyList<Series> series, string yLabel = "") {
        StringBuilder svg = Heading(title);
        double place = 8;
        for (int i = 0; i < series.Count && series.Count > 1; i++) {
            string name = Shorten(series[i].Name, 24);
            svg.Append(Text($"<line x1='{place:F1}' x2='{place + 14:F1}' y1='37' y2='37' class='l' stroke='var(--s{i + 1})'/><text x='{place + 19:F1}' y='41'>{Escape(name)}</text>"));
            place += 34 + Measure(name);
        }
        foreach (double tick in y.Ticks) {
            svg.Append(Text($"<line class='g' x1='{Left}' x2='{Width - Right}' y1='{y.At(tick):F1}' y2='{y.At(tick):F1}'/><text x='{Left - 8}' y='{y.At(tick) + 4:F1}' text-anchor='end'>{Number(tick)}</text>"));
        }
        foreach (double tick in x.Ticks) {
            svg.Append(Text($"<text x='{x.At(tick):F1}' y='{Height - Bottom + 17}' text-anchor='middle'>{Number(tick)}</text>"));
        }
        svg.Append(Text($"<line class='a' x1='{Left}' x2='{Width - Right}' y1='{Height - Bottom}' y2='{Height - Bottom}'/>"))
           .Append(Text($"<text x='{(Left + Width - Right) / 2}' y='{Height - 8}' text-anchor='middle'>{Escape(xLabel)}</text>"));
        if (yLabel.Length > 0) {
            int middle = (Top + Height - Bottom) / 2;
            svg.Append($"<text transform='rotate(-90 12 {middle})' x='12' y='{middle}' text-anchor='middle'>{Escape(yLabel)}</text>");
        }
        return svg;
    }

    static int ColorOf(double value, double low, double high, bool log) {
        if (!IsUsable(value, log)) {
            return -1;
        }
        double share = high <= low ? 0 : log ? Math.Log(value / low) / Math.Log(high / low) : (value - low) / (high - low);
        return Math.Clamp((int) (share * ColorSteps), 0, ColorSteps - 1);
    }

    static void ColorKey(StringBuilder svg, double x, double y, double low, double high) {
        for (int step = 0; step < ColorSteps; step++) {
            svg.Append(Text($"<rect x='{x + 14 * step:F1}' y='{y:F1}' width='14.5' height='8' fill='var(--q{step})'/>"));
        }
        svg.Append(Text($"<text x='{x:F1}' y='{y + 22:F1}'>{Number(low)}</text><text x='{x + 14 * ColorSteps:F1}' y='{y + 22:F1}' text-anchor='end'>{Number(high)}</text>"));
    }

    /// <summary>Heights from 0 to 1. Undefined and infinite ones count as the highest.</summary>
    static (double[,] Shown, double Low, double High) Scale(double[,] heights, bool log) {
        double[] finite = [.. heights.Cast<double>().Where(value => IsUsable(value, log))];
        if (finite.Length is 0 || heights.GetLength(0) < 2 || heights.GetLength(1) < 2) {
            throw new ArgumentException("A landscape needs at least 2 by 2 usable heights.", nameof(heights));
        }
        double low = finite.Min(), high = finite.Max();
        double[,] shown = new double[heights.GetLength(0), heights.GetLength(1)];
        for (int row = 0; row < shown.GetLength(0); row++) {
            for (int column = 0; column < shown.GetLength(1); column++) {
                double value = heights[row, column];
                shown[row, column] = !IsUsable(value, log) ? (log && value <= 0 ? 0 : 1)
                    : high <= low ? 0 : log ? Math.Log(value / low) / Math.Log(high / low) : (value - low) / (high - low);
            }
        }
        return (shown, low, high);
    }

    /// <summary>Adds the piece of a height line that crosses one cell.</summary>
    static void AddContour(StringBuilder path, double[,] shown, int row, int column, double level, Func<double, double> placeX, Func<double, double> placeY) {
        (int Row, int Column)[] corners = [(row, column), (row, column + 1), (row + 1, column + 1), (row + 1, column)];
        List<string> crossings = [];
        for (int side = 0; side < 4; side++) {
            (int Row, int Column) from = corners[side], to = corners[(side + 1) % 4];
            double first = shown[from.Row, from.Column], second = shown[to.Row, to.Column];
            if (first < level != second < level) {
                double share = (level - first) / (second - first);
                crossings.Add(Text($"{placeX(from.Column + share * (to.Column - from.Column)):F1} {placeY(from.Row + share * (to.Row - from.Row)):F1}"));
            }
        }
        for (int i = 0; i + 1 < crossings.Count; i += 2) {
            path.Append($"M{crossings[i]}L{crossings[i + 1]}");
        }
    }

    static string[][] GridTable(double[,] heights) => [["row", .. Enumerable.Range(0, heights.GetLength(1)).Select(column => $"{column}")],
        .. Enumerable.Range(0, heights.GetLength(0)).Select(row => (string[]) [$"{row}", .. Enumerable.Range(0, heights.GetLength(1)).Select(column => Number(heights[row, column]))])];

    /// <summary>Turns values into pixels and finds round numbers to print.</summary>
    private sealed class Axis {
        private readonly double low;
        private readonly double high;
        private readonly double from;
        private readonly double to;
        private readonly bool log;

        /// <summary>Fits an axis around values.</summary>
        /// <param name="values">All values to show.</param>
        /// <param name="log">Equal steps multiply the value.</param>
        /// <param name="from">Pixel of the lowest value.</param>
        /// <param name="to">Pixel of the highest value.</param>
        /// <param name="tight">End exactly at the lowest and highest value instead of at round numbers.</param>
        public Axis(double[] values, bool log, double from, double to, bool tight = false) {
            (this.log, this.from, this.to) = (log, from, to);
            low = values.Length > 0 ? values.Min() : log ? 0.1 : 0;
            high = values.Length > 0 ? values.Max() : 1;
            if (high <= low) {
                double margin = low is 0 ? 0.5 : Math.Abs(low) * 0.5;
                (low, high) = log ? (low / 2, low * 2) : (low - margin, low + margin);
            }
            if (log) {
                int first = (int) Math.Floor(Math.Log10(low)), last = (int) Math.Ceiling(Math.Log10(high)), every = Math.Max(1, (last - first + 5) / 6);
                double[] factors = last - first <= 2 ? [1, 2, 5] : [1];
                Ticks = [.. Enumerable.Range(first, last - first + 1).Where(power => (power - first) % every is 0).SelectMany(power => factors.Select(factor => factor * Math.Pow(10, power)))];
            } else {
                double rough = (high - low) / 5, unit = Math.Pow(10, Math.Floor(Math.Log10(rough)));
                double step = unit * (rough / unit < 1.5 ? 1 : rough / unit < 3.5 ? 2 : rough / unit < 7.5 ? 5 : 10);
                if (Array.TrueForAll(values, double.IsInteger)) {
                    step = Math.Max(1, step);                    // there is no epoch 1.5
                }
                double start = Math.Floor(low / step), end = Math.Ceiling(high / step);
                if (!tight) {
                    (low, high) = (start * step, end * step);
                }
                Ticks = [.. Enumerable.Range(0, (int) (end - start) + 1).Select(i => (start + i) * step)];
            }
            double slack = 1e-9 * (high - low);
            Ticks = [.. Ticks.Where(tick => tick >= low - slack && tick <= high + slack).Select(tick => Math.Abs(tick) < slack ? 0 : tick)];
        }

        /// <summary>Round numbers inside the axis.</summary>
        public double[] Ticks { get; }

        /// <summary>Pixel of a value.</summary>
        public double At(double value) {
            double share = log ? Math.Log(value / low) / Math.Log(high / low) : (value - low) / (high - low);
            return from + share * (to - from);
        }
    }
}
