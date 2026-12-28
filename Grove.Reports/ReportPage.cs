using System.Globalization;
using System.Text;
using System.Text.Json;
using Grove.Diagnostics;
using Grove.Train;

namespace Grove.Reports;

/// <summary>Builds the HTML pages. Everything is inside the file, so it can be moved or sent as it is.</summary>
static class ReportPage {
    const string DataStart = "<script type=\"application/json\" id=\"run\">";

    const string Style = """
        body{margin:0;padding:24px;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
        main{max-width:1320px;margin:auto}h1{font-size:22px;margin:0}h2{font-size:15px;margin:24px 0 8px}.status{color:var(--ink2);margin:4px 0 16px}
        .tiles{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:16px}.tile{background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:10px 14px}.tile span{display:block;color:var(--ink2);font-size:12px}.tile b{font-size:18px;font-weight:600}
        .charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:16px}figure{margin:0;background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:12px;min-width:0;position:relative}
        figure svg{display:block;width:100%;height:auto}details{margin-top:8px;color:var(--ink2);font-size:12px}summary{cursor:pointer}.scroll{overflow:auto;max-height:340px}
        table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}td,th{padding:4px 12px 4px 0;text-align:left;border-bottom:1px solid var(--grid);white-space:nowrap}th{color:var(--ink2);font-weight:500}a{color:inherit}
        #tip{position:fixed;display:none;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.18);z-index:9}
        #tip div{white-space:nowrap}#tip b{margin-right:6px}#tip span{color:var(--ink2)}#tip i{display:inline-block;width:12px;height:2px;margin-right:6px;vertical-align:middle}
        .m:hover{filter:brightness(1.12)}svg.grove:focus-visible{outline:2px solid var(--s1);outline-offset:2px}
        """;

    // Shows the values under the pointer. With the keyboard, the arrow keys move along a line chart.
    const string Script = """
        const tip=document.createElement('div');tip.id='tip';document.body.append(tip);
        const show=(rows,x,y)=>{tip.replaceChildren(...rows.map(([value,name,color])=>{const row=document.createElement('div');if(color){const key=document.createElement('i');key.style.background=color;row.append(key)}
        const strong=document.createElement('b');strong.textContent=value;const label=document.createElement('span');label.textContent=name;row.append(strong,label);return row}));
        tip.style.display='block';tip.style.left=Math.min(x+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(y+14,innerHeight-tip.offsetHeight-8)+'px'};
        const hide=()=>{tip.style.display='none'};
        document.querySelectorAll('.m').forEach(mark=>{const title=mark.querySelector('title');if(!title)return;const text=title.textContent;title.remove();
        mark.addEventListener('pointermove',event=>show([[text,'']],event.clientX,event.clientY));mark.addEventListener('pointerleave',hide)});
        document.querySelectorAll('.points').forEach(group=>{const data=JSON.parse(group.dataset.points),svg=group.ownerSVGElement,ns='http://www.w3.org/2000/svg';if(!data.x.length)return;
        const line=document.createElementNS(ns,'line');line.setAttribute('class','a');line.setAttribute('y1',data.top);line.setAttribute('y2',data.bottom);line.style.display='none';
        const dots=data.series.map((_,i)=>{const dot=document.createElementNS(ns,'circle');dot.setAttribute('class','d');dot.setAttribute('r',4);dot.style.fill=`var(--s${i+1})`;dot.style.display='none';return dot});group.append(line,...dots);
        let at=data.x.length-1;const move=(index,x,y)=>{at=index;line.style.display='';line.setAttribute('x1',data.x[at]);line.setAttribute('x2',data.x[at]);
        const rows=[[data.at[at],data.label]];data.series.forEach((series,i)=>{const visible=series.y[at]!==null;dots[i].style.display=visible?'':'none';if(visible){dots[i].setAttribute('cx',data.x[at]);dots[i].setAttribute('cy',series.y[at]);rows.push([series.text[at],series.name,`var(--s${i+1})`])}});show(rows,x,y)};
        const leave=()=>{line.style.display='none';dots.forEach(dot=>dot.style.display='none');hide()};
        svg.addEventListener('pointermove',event=>{const box=svg.getBoundingClientRect(),x=(event.clientX-box.left)*svg.viewBox.baseVal.width/box.width;let best=0;data.x.forEach((place,i)=>{if(Math.abs(place-x)<Math.abs(data.x[best]-x))best=i});move(best,event.clientX,event.clientY)});
        svg.addEventListener('pointerleave',leave);svg.tabIndex=0;svg.addEventListener('blur',leave);
        svg.addEventListener('keydown',event=>{const step={ArrowLeft:-1,ArrowRight:1}[event.key];if(!step)return;event.preventDefault();const box=svg.getBoundingClientRect(),next=Math.max(0,Math.min(data.x.length-1,at+step));move(next,box.left+data.x[next]*box.width/svg.viewBox.baseVal.width,box.top+box.height/2)})});
        """;

    /// <summary>A chart with its numbers in a table that can be opened.</summary>
    public static string Figure(Chart chart) => $"<figure>{chart.ToSvg(withStyle: false)}{(chart.Table.Count > 1 ? $"<details><summary>Numbers</summary><div class='scroll'>{Table(chart.Table)}</div></details>" : "")}</figure>";

    /// <summary>A heading with a table.</summary>
    public static string Section(string heading, IReadOnlyList<string[]> rows) => $"<h2>{Chart.Escape(heading)}</h2><div class='scroll'>{Table(rows)}</div>";

    static string Table(IReadOnlyList<string[]> rows) {
        StringBuilder html = new("<table>");
        for (int row = 0; row < rows.Count; row++) {
            string tag = row is 0 ? "th" : "td";
            html.Append("<tr>").AppendJoin("", rows[row].Select(cell => $"<{tag}>{Chart.Escape(cell)}</{tag}>")).Append("</tr>");
        }
        return html.Append("</table>").ToString();
    }

    /// <summary>Writes a whole page. A reader never sees half of it.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="title">Title of the page.</param>
    /// <param name="body">HTML of the content.</param>
    /// <param name="refresh">Let the browser load the page again every few seconds.</param>
    /// <param name="data">JSON to keep inside the page, or null.</param>
    public static void Write(string path, string title, string body, bool refresh, string? data) {
        if (Path.GetDirectoryName(path) is { Length: > 0 } folder) {
            Directory.CreateDirectory(folder);
        }
        string kept = data is null ? "" : $"{DataStart}{data.Replace("<", "\\u003C")}</script>";
        string page = $"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>{(refresh ? "<meta http-equiv='refresh' content='3'>" : "")}"
            + $"<title>{Chart.Escape(title)}</title><style>{Chart.Style}{Style}</style></head><body class='grove'><main><h1>{Chart.Escape(title)}</h1>{body}</main>{kept}<script>{Script}</script></body></html>";
        string partial = path + ".partial";
        File.WriteAllText(partial, page);
        const int Attempts = 5;
        for (int attempt = 1; attempt <= Attempts; attempt++) {
            try {
                File.Move(partial, path, overwrite: true);
                return;
            } catch (Exception error) when (error is IOException or UnauthorizedAccessException) {
                // A browser may be reading the old file right now. The training must not fail for that, and the next update brings the new page.
                Thread.Sleep(20 * attempt);
            }
        }
    }

    /// <summary>Reads the data that a report keeps inside its page, or returns null for other pages.</summary>
    public static HtmlReport.RunData? ReadData(string path) {
        string page = File.ReadAllText(path);
        int start = page.IndexOf(DataStart, StringComparison.Ordinal);
        if (start < 0) {
            return null;
        }
        start += DataStart.Length;
        int end = page.IndexOf("</script>", start, StringComparison.Ordinal);
        try {
            return end < 0 ? null : JsonSerializer.Deserialize<HtmlReport.RunData>(page[start..end], HtmlReport.JsonOptions);
        } catch (JsonException) {
            return null;
        }
    }
}

/// <summary>Compares several training runs.</summary>
/// <remarks>Use it once you have several reports, to see which settings were better. More in the <see href="https://sect19n.github.io/Grove/guides/training.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/TrainingExamples.cs" region="HtmlReport" /></example>
public static class RunOverview {
    /// <summary>Writes a page with one row per run, from the reports in a folder.</summary>
    /// <param name="folder">Folder with files written by <see cref="HtmlReport"/>.</param>
    /// <param name="metric">Score to compare, or null for the validation loss.</param>
    /// <param name="higherIsBetter">True for scores such as accuracy.</param>
    /// <param name="name">File name of the page inside the folder.</param>
    /// <returns>Path of the page.</returns>
    public static string Write(string folder, string? metric = null, bool higherIsBetter = false, string name = "overview.html") {
        double Value(HtmlReport.RunRow row) => metric is null ? row.ValidationLoss ?? row.TrainingLoss : row.Metrics.GetValueOrDefault(metric, double.NaN);
        List<(string File, HtmlReport.RunData Data, HtmlReport.RunRow Best)> runs = [];
        foreach (string file in Directory.EnumerateFiles(folder, "*.html").Order(StringComparer.Ordinal)) {
            if (ReportPage.ReadData(file) is HtmlReport.RunData data && data.Rows.Where(row => double.IsFinite(Value(row))).ToArray() is { Length: > 0 } rows) {
                runs.Add((Path.GetFileName(file), data, higherIsBetter ? rows.MaxBy(Value)! : rows.MinBy(Value)!));
            }
        }
        if (runs.Count is 0) {
            throw new ArgumentException($"No reports{(metric is null ? "" : $" with the metric '{metric}'")} in {folder}.", nameof(folder));
        }
        runs = [.. higherIsBetter ? runs.OrderByDescending(run => Value(run.Best)) : runs.OrderBy(run => Value(run.Best))];
        string what = metric ?? "validation loss";
        // Settings that are the same everywhere explain nothing.
        string[] different = [.. runs.SelectMany(run => run.Data.Settings.Keys).Distinct().Where(key => runs.Select(run => run.Data.Settings.GetValueOrDefault(key, "")).Distinct().Count() > 1)];
        const int MostLines = 8;
        Series[] lines = [.. runs.Take(MostLines).Select(run => new Series(run.Data.Title, [.. run.Data.Rows.Select(row => (double) row.Epoch)], [.. run.Data.Rows.Select(Value)]))];
        StringBuilder page = new($"<p class='status'>{runs.Count} runs, best first</p><div class='charts'>");
        page.Append(ReportPage.Figure(Chart.Lines(runs.Count > MostLines ? $"{what}: the best {MostLines} runs" : what, "epoch", lines)));
        page.Append(ReportPage.Figure(Chart.Bars($"Best {what}", [.. runs.Select(run => run.Data.Title)], [.. runs.Select(run => Value(run.Best))])));
        page.Append("</div><h2>Runs</h2><div class='scroll'><table><tr>").AppendJoin("", ((string[]) ["run", $"best {what}", "at epoch", "epochs", "time", .. different]).Select(text => $"<th>{Chart.Escape(text)}</th>")).Append("</tr>");
        foreach ((string file, HtmlReport.RunData data, HtmlReport.RunRow best) in runs) {
            string[] cells = [Chart.Number(Value(best)), $"{best.Epoch}", $"{data.Rows[^1].Epoch}", $"{Chart.Number(Math.Round(data.Rows.Sum(row => row.Seconds), 1))} s", .. different.Select(key => data.Settings.GetValueOrDefault(key, ""))];
            page.Append($"<tr><td><a href='{Uri.EscapeDataString(file)}'>{Chart.Escape(data.Title)}</a></td>").AppendJoin("", cells.Select(text => $"<td>{Chart.Escape(text)}</td>")).Append("</tr>");
        }
        page.Append("</table></div>");
        string path = Path.Combine(folder, name);
        ReportPage.Write(path, "Training runs", page.ToString(), refresh: false, data: null);
        return path;
    }
}

/// <summary>Draws results of other parts of the library.</summary>
public static class ChartExtensions {
    /// <summary>Loss of the first sweep at each rate, with the suggestion marked. Without a sweep, it is the same as <see cref="ToRunsChart"/>.</summary>
    /// <param name="trial">Result of <see cref="LearningRateFinder"/>.</param>
    /// <returns>The chart.</returns>
    public static Chart ToChart(this RateTrial trial) => trial.Rates.Count is 0 ? trial.ToRunsChart() : Chart.Lines("Loss while the learning rate rises", "learning rate", [new Series("loss", trial.Rates, trial.Losses)], logX: true, mark: trial.Suggestion);

    /// <summary>Smoothed losses of the short trainings, one line for each rate. It shows why a rate was suggested. Lines stop where the loss is far above the start.</summary>
    /// <param name="trial">Result of <see cref="LearningRateFinder"/>.</param>
    /// <returns>The chart. With more than eight rates, it shows those that trained longest.</returns>
    public static Chart ToRunsChart(this RateTrial trial) {
        const int MostLines = 8;
        const double Smoothing = 0.9, Highest = 2;
        double limit = Highest * trial.Runs.SelectMany(run => run.Losses.Take(1)).Select(Math.Abs).DefaultIfEmpty(1).Max();
        return Chart.Lines("Loss with each learning rate", "update", [.. trial.Runs.OrderByDescending(run => run.Losses.Count).Take(MostLines).OrderBy(run => run.Rate)
            .Select(run => new Series(run.Rate.ToString("G2", CultureInfo.InvariantCulture) + (run.Rate == trial.Suggestion ? " (suggested)" : ""), [.. Smooth(run.Losses).TakeWhile(loss => loss < limit)]))
            .Where(series => series.Y.Count > 0)]);

        static IEnumerable<double> Smooth(IReadOnlyList<double> losses) {
            double average = 0, weight = 0;
            foreach (double loss in losses) {
                (average, weight) = (Smoothing * average + (1 - Smoothing) * loss, Smoothing * weight + 1 - Smoothing);
                yield return average / weight;
            }
        }
    }

    /// <summary>The landscape from above.</summary>
    /// <param name="landscape">Measured landscape.</param>
    /// <param name="title">Heading.</param>
    /// <returns>The chart.</returns>
    public static Chart ToContour(this LossLandscape landscape, string title = "Loss landscape from above") => Chart.Contour(title, landscape.Losses, landscape.Reach, logHeight: true);

    /// <summary>The landscape from the side.</summary>
    /// <param name="landscape">Measured landscape.</param>
    /// <param name="title">Heading.</param>
    /// <returns>The chart.</returns>
    public static Chart ToSurface(this LossLandscape landscape, string title = "Loss landscape") => Chart.Surface(title, landscape.Losses, logHeight: true);
}
