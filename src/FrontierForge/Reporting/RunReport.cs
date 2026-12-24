using System.Globalization;
using System.Net;
using System.Text;
using FrontierForge.Training;

namespace FrontierForge.Reporting;

/// <summary>Writes one self-contained page for a training run: its error over time, and what the model wrote at each stage.</summary>
public static class RunReport
{
    public const string FileName = "report.html";

    public static string Write(string runDirectory)
    {
        var entries = MetricsLog.Read(Path.Combine(runDirectory, MetricsLog.FileName));
        if (entries.Count == 0) throw new InvalidOperationException($"No training log was found in '{runDirectory}'.");
        var path = Path.Combine(runDirectory, FileName);
        File.WriteAllText(path, Render(Path.GetFileName(Path.GetFullPath(runDirectory)), entries));
        return path;
    }

    public static string Render(string name, IReadOnlyList<MetricsEntry> entries)
    {
        var heldOut = entries.Where(entry => entry.ValidationLoss is not null).ToArray();
        var samples = entries.Where(entry => !string.IsNullOrEmpty(entry.Sample)).ToArray();
        var last = entries[^1];
        var best = heldOut.Length > 0 ? heldOut.MinBy(entry => entry.ValidationLoss) : null;

        var html = new StringBuilder();
        html.Append($$"""
            <!doctype html>
            <html lang="en">
            <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>{{Encode(name)}} · training run</title>
            <style>
              /*! house.css */
              main { max-width: 980px; margin: 0 auto; padding: 0 24px 56px; }
              h1 { margin: 0; padding: 28px 0 20px; font: 600 40px/1 var(--font-display); text-transform: uppercase; letter-spacing: .01em; }
              h2 { margin: 40px 0 14px; }
              .figures { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }
              .figure { padding: 16px 18px; }
              .figure b { display: block; font: 600 40px/1 var(--font-display); font-variant-numeric: tabular-nums; }
              .figure span { color: var(--text-muted); font-size: 13px; }
              svg { width: 100%; height: auto; }
              .axis { stroke: var(--line); } .tick { fill: var(--text-muted); font: 12px var(--font-mono); }
              .train { stroke: var(--accent); } .held { stroke: var(--viz-2); } .dot { fill: var(--viz-2); }
              .key { display: flex; gap: 18px; color: var(--text-secondary); font-size: 13px; margin-top: 10px; }
              .key i { display: inline-block; width: 18px; height: 3px; border-radius: var(--radius-pill); vertical-align: middle; margin-right: 6px; }
              .key .train-key { background: var(--accent); } .key .held-key { background: var(--viz-2); }
              .sample { display: grid; grid-template-columns: 110px 1fr; gap: 16px; padding: 14px 0; border-top: 1px solid var(--line); }
              .sample p { margin: 0; font: 17px/1.55 var(--font-sans); white-space: pre-wrap; overflow-wrap: anywhere; }
            </style>
            </head>
            <body>
            <header class="hs-bar">
              <div class="hs-name">FrontierForge</div>
              <div class="hs-kicker">Training run</div>
            </header>
            <main>
            <h1>{{Encode(name)}}</h1>
            <div class="figures">
              <div class="figure hs-block"><b>{{last.Step.ToString("N0", CultureInfo.InvariantCulture)}}</b><span>steps</span></div>
              <div class="figure hs-block"><b>{{Number(last.TrainingLoss)}}</b><span>training error</span></div>
            """);
        if (best is not null)
        {
            html.Append($"""  <div class="figure hs-block"><b>{Number(best.ValidationLoss!.Value)}</b><span>best held-out error, step {best.Step.ToString("N0", CultureInfo.InvariantCulture)}</span></div>""").AppendLine();
        }
        html.Append($"""  <div class="figure hs-block"><b>{Duration(last.ElapsedSeconds)}</b><span>training time</span></div>""").AppendLine();
        html.Append($"""  <div class="figure hs-block"><b>{entries.Average(entry => entry.TokensPerSecond).ToString("N0", CultureInfo.InvariantCulture)}</b><span>tokens a second</span></div>""").AppendLine();
        html.AppendLine("</div>");

        html.AppendLine("""<h2 class="hs-kicker">Error</h2>""");
        html.AppendLine(Chart(entries, heldOut));
        html.Append("""<div class="key"><span><i class="train-key"></i>Text it trains on</span>""");
        if (heldOut.Length > 0) html.Append("""<span><i class="held-key"></i>Text it never sees</span>""");
        html.AppendLine("</div>");

        if (samples.Length > 0)
        {
            html.AppendLine("""<h2 class="hs-kicker">What it wrote</h2>""");
            foreach (var entry in samples)
            {
                html.AppendLine($"""<div class="sample"><div class="hs-kicker">step {entry.Step.ToString("N0", CultureInfo.InvariantCulture)}</div><p>{Encode(entry.Sample!)}</p></div>""");
            }
        }
        html.AppendLine("</main>\n</body>\n</html>");
        return Style.HouseStyle.Apply(html.ToString());
    }

    private static string Chart(IReadOnlyList<MetricsEntry> entries, IReadOnlyList<MetricsEntry> heldOut)
    {
        const double width = 940, height = 360, left = 52, right = 16, top = 18, bottom = 36;
        var maxStep = Math.Max(1, entries[^1].Step);
        var values = entries.Select(entry => entry.TrainingLoss).Concat(heldOut.Select(entry => entry.ValidationLoss!.Value)).ToArray();
        var low = Math.Floor(values.Min() * 2) / 2;
        var high = Math.Ceiling(values.Max() * 2) / 2;
        if (high - low < 0.5) high = low + 0.5;

        double X(long step) => left + (width - left - right) * step / maxStep;
        double Y(double loss) => top + (height - top - bottom) * (high - loss) / (high - low);
        string Points(IEnumerable<(long Step, double Loss)> line) =>
            string.Join(" ", line.Select(point => $"{X(point.Step).ToString("F1", CultureInfo.InvariantCulture)},{Y(point.Loss).ToString("F1", CultureInfo.InvariantCulture)}"));

        var svg = new StringBuilder();
        svg.Append($"""<svg class="hs-block" viewBox="0 0 {width} {height}" role="img" aria-label="Error falling as training goes on">""");
        for (var index = 0; index <= 4; index++)
        {
            var loss = low + (high - low) * index / 4;
            var y = Y(loss).ToString("F1", CultureInfo.InvariantCulture);
            svg.Append($"""<line class="axis" x1="{left}" x2="{width - right}" y1="{y}" y2="{y}"/><text class="tick" x="{left - 8}" y="{y}" text-anchor="end" dominant-baseline="middle">{Number(loss)}</text>""");
            var step = maxStep * index / 4;
            // The last label is tucked in from the edge so it is not cut off.
            var anchor = index == 4 ? "end" : index == 0 ? "start" : "middle";
            svg.Append($"""<text class="tick" x="{X(step).ToString("F1", CultureInfo.InvariantCulture)}" y="{height - 12}" text-anchor="{anchor}">{step.ToString("N0", CultureInfo.InvariantCulture)}</text>""");
        }
        svg.Append($"""<polyline class="train" fill="none" stroke-width="2" stroke-linejoin="round" points="{Points(entries.Select(entry => (entry.Step, entry.TrainingLoss)))}"/>""");
        if (heldOut.Count > 0)
        {
            svg.Append($"""<polyline class="held" fill="none" stroke-width="2" stroke-linejoin="round" points="{Points(heldOut.Select(entry => (entry.Step, entry.ValidationLoss!.Value)))}"/>""");
            foreach (var entry in heldOut)
            {
                svg.Append($"""<circle class="dot" r="3" cx="{X(entry.Step).ToString("F1", CultureInfo.InvariantCulture)}" cy="{Y(entry.ValidationLoss!.Value).ToString("F1", CultureInfo.InvariantCulture)}"/>""");
            }
        }
        return svg.Append("</svg>").ToString();
    }

    private static string Number(double value) => value.ToString("F2", CultureInfo.InvariantCulture);

    private static string Duration(double seconds) =>
        seconds < 90 ? $"{seconds:F0} s" : seconds < 5400 ? $"{seconds / 60:F0} min" : $"{seconds / 3600:F1} h";

    private static string Encode(string text) => WebUtility.HtmlEncode(text);
}
