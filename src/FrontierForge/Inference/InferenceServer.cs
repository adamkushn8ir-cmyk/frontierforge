using System.Net;
using System.Text;
using System.Text.Json;
using FrontierForge.Model;

namespace FrontierForge.Inference;

public sealed class InferenceServer
{
    private readonly DecoderOnlyTransformer _model;
    private readonly TextGenerator _generator = new();
    private readonly SemaphoreSlim _generationGate = new(1, 1);
    private readonly JsonSerializerOptions _json = new(JsonSerializerDefaults.Web) { WriteIndented = true };

    public InferenceServer(DecoderOnlyTransformer model) => _model = model;

    public async Task RunAsync(string prefix, CancellationToken cancellationToken)
    {
        if (!prefix.EndsWith('/')) prefix += "/";
        using var listener = new HttpListener();
        listener.Prefixes.Add(prefix);
        listener.Start();
        Console.WriteLine($"Inference server listening on {prefix}");
        Console.WriteLine("POST JSON to /generate or GET /health. Keep this endpoint private unless you add authentication and rate limits.");

        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                HttpListenerContext context;
                try
                {
                    context = await listener.GetContextAsync().WaitAsync(cancellationToken);
                }
                catch (OperationCanceledException)
                {
                    break;
                }

                await HandleAsync(context, cancellationToken);
            }
        }
        finally
        {
            listener.Stop();
        }
    }

    private async Task HandleAsync(HttpListenerContext context, CancellationToken cancellationToken)
    {
        try
        {
            var path = context.Request.Url?.AbsolutePath.TrimEnd('/') ?? string.Empty;
            if (context.Request.HttpMethod == "GET" && path.Equals("/health", StringComparison.OrdinalIgnoreCase))
            {
                await WriteJsonAsync(context.Response, HttpStatusCode.OK, new { status = "ok", model = _model.Config.Name }, cancellationToken);
                return;
            }

            if (context.Request.HttpMethod != "POST" || !path.Equals("/generate", StringComparison.OrdinalIgnoreCase))
            {
                await WriteJsonAsync(context.Response, HttpStatusCode.NotFound, new { error = "Use GET /health or POST /generate." }, cancellationToken);
                return;
            }

            using var reader = new StreamReader(context.Request.InputStream, context.Request.ContentEncoding ?? Encoding.UTF8);
            var body = await reader.ReadToEndAsync(cancellationToken);
            var request = JsonSerializer.Deserialize<GenerationRequest>(body, _json)
                ?? throw new InvalidDataException("Request body is empty or invalid JSON.");
            request.Validate();

            await _generationGate.WaitAsync(cancellationToken);
            string text;
            try
            {
                text = _generator.Generate(_model, request.Prompt, request.MaxNewTokens, request.Temperature, request.TopK);
            }
            finally
            {
                _generationGate.Release();
            }

            await WriteJsonAsync(context.Response, HttpStatusCode.OK, new GenerationResponse(text), cancellationToken);
        }
        catch (OperationCanceledException)
        {
            TryClose(context.Response);
        }
        catch (Exception exception)
        {
            try
            {
                await WriteJsonAsync(context.Response, HttpStatusCode.BadRequest, new { error = exception.Message }, CancellationToken.None);
            }
            catch
            {
                TryClose(context.Response);
            }
        }
    }

    private async Task WriteJsonAsync(HttpListenerResponse response, HttpStatusCode status, object payload, CancellationToken cancellationToken)
    {
        var bytes = JsonSerializer.SerializeToUtf8Bytes(payload, _json);
        response.StatusCode = (int)status;
        response.ContentType = "application/json; charset=utf-8";
        response.ContentLength64 = bytes.Length;
        await response.OutputStream.WriteAsync(bytes, cancellationToken);
        response.Close();
    }

    private static void TryClose(HttpListenerResponse response)
    {
        try { response.Close(); } catch { }
    }
}

public sealed record GenerationRequest
{
    public string Prompt { get; init; } = string.Empty;
    public int MaxNewTokens { get; init; } = 200;
    public double Temperature { get; init; } = 0.8;
    public int TopK { get; init; } = 50;

    public void Validate()
    {
        if (string.IsNullOrWhiteSpace(Prompt)) throw new ArgumentException("prompt is required.");
        if (MaxNewTokens is < 1 or > 4096) throw new ArgumentOutOfRangeException(nameof(MaxNewTokens), "maxNewTokens must be between 1 and 4096.");
        if (Temperature is <= 0 or > 5) throw new ArgumentOutOfRangeException(nameof(Temperature), "temperature must be greater than 0 and no more than 5.");
        if (TopK < 0) throw new ArgumentOutOfRangeException(nameof(TopK));
    }
}

public sealed record GenerationResponse(string Text);
