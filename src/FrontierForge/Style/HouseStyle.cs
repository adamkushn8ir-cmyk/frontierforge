using System.Reflection;
using System.Text;

namespace FrontierForge.Style;

/// <summary>
/// The look the writing page and the training report share: one stylesheet, house.css, written
/// into a page where the page says so. Both are single files, so the lettering travels with them.
/// </summary>
internal static class HouseStyle
{
    public const string Marker = "/*! house.css */";

    private static readonly Lazy<string> Css = new(() =>
    {
        using var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("FrontierForge.Style.house.css")
            ?? throw new InvalidOperationException("The stylesheet is missing from this build.");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    });

    public static string Apply(string html) => html.Replace(Marker, Css.Value, StringComparison.Ordinal);
}
