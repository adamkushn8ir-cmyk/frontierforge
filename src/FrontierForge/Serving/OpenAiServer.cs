using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using FrontierForge.Inference;

namespace FrontierForge.Serving;

/// <summary>
/// Serves a trained model over the same HTTP interface OpenAI's API uses, so tools written for that
/// can talk to this model by changing one address.
/// </summary>
public sealed class OpenAiServer(TextGenerator generator, string modelName, string? apiKey = null)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
    };

    // One piece of writing at a time: the maths already uses every core.
    private readonly SemaphoreSlim _oneAtATime = new(1, 1);
    private readonly long _created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

    public async Task RunAsync(string prefix, CancellationToken cancellation)
    {
        if (!prefix.EndsWith('/')) prefix += "/";
        using var listener = new HttpListener();
        listener.Prefixes.Add(prefix);
        listener.Start();

        var requests = new List<Task>();
        try
        {
            while (!cancellation.IsCancellationRequested)
            {
                var context = await listener.GetContextAsync().WaitAsync(cancellation);
                requests.RemoveAll(task => task.IsCompleted);
                requests.Add(Task.Run(() => HandleAsync(context, cancellation), CancellationToken.None));
            }
        }
        catch (OperationCanceledException)
        {
        }
        finally
        {
            listener.Stop();
            await Task.WhenAll(requests);
        }
    }

    private async Task HandleAsync(HttpListenerContext context, CancellationToken cancellation)
    {
        var response = context.Response;
        try
        {
            var path = context.Request.Url?.AbsolutePath.TrimEnd('/') ?? "";
            var method = context.Request.HttpMethod;

            if (method == "GET" && path is "" or "/index.html")
            {
                await WriteAsync(response, 200, "text/html; charset=utf-8", Page.Value, cancellation);
                return;
            }
            if (method == "GET" && path == "/health")
            {
                await WriteJsonAsync(response, 200, new { status = "ok", model = modelName }, cancellation);
                return;
            }
            if (!path.StartsWith("/v1/", StringComparison.Ordinal)) throw new ApiException(404, "not_found", $"There is nothing at {path}.");
            if (apiKey is not null && context.Request.Headers["Authorization"] != $"Bearer {apiKey}")
                throw new ApiException(401, "invalid_api_key", "Send the API key as 'Authorization: Bearer <key>'.");

            switch (method, path)
            {
                case ("GET", "/v1/models"):
                    await WriteJsonAsync(response, 200, new { @object = "list", data = new[] { new { id = modelName, @object = "model", created = _created, owned_by = "frontierforge" } } }, cancellation);
                    break;
                case ("POST", "/v1/completions"):
                    await CompleteAsync(context, chat: false, cancellation);
                    break;
                case ("POST", "/v1/chat/completions"):
                    await CompleteAsync(context, chat: true, cancellation);
                    break;
                default:
                    throw new ApiException(404, "not_found", $"There is nothing at {method} {path}.");
            }
        }
        catch (ApiException exception)
        {
            await TryWriteErrorAsync(response, exception.Status, exception.Code, exception.Message);
        }
        catch (Exception exception) when (exception is ArgumentException or JsonException or InvalidOperationException or KeyNotFoundException)
        {
            // .NET adds "(Parameter 'x')" to some messages, naming a C# argument the caller never saw.
            var message = exception.Message;
            var suffix = message.IndexOf(" (Parameter '", StringComparison.Ordinal);
            await TryWriteErrorAsync(response, 400, "invalid_request_error", suffix > 0 ? message[..suffix] : message);
        }
        catch (Exception exception) when (exception is OperationCanceledException or HttpListenerException or IOException)
        {
            // The caller went away, or the server is stopping.
            try { response.Abort(); } catch { }
        }
        catch (Exception exception)
        {
            await TryWriteErrorAsync(response, 500, "server_error", exception.Message);
        }
    }

    private async Task CompleteAsync(HttpListenerContext context, bool chat, CancellationToken cancellation)
    {
        using var reader = new StreamReader(context.Request.InputStream, Encoding.UTF8);
        using var body = JsonDocument.Parse(await reader.ReadToEndAsync(cancellation));
        var request = body.RootElement;
        if (request.ValueKind != JsonValueKind.Object) throw new ApiException(400, "invalid_request_error", "The request body must be a JSON object.");

        var prompt = chat ? ChatPrompt(request) : TextPrompt(request);

        // OpenAI asks for these two ways: chat takes "logprobs": true and a count in "top_logprobs",
        // the older completions call takes the count itself in "logprobs".
        int? reported = chat
            ? Flag(request, "logprobs") ? Number(request, "top_logprobs") ?? 0 : null
            : Number(request, "logprobs");
        if (reported is < 0 or > GenerationOptions.MaximumAlternatives)
            throw new ApiException(400, "invalid_request_error", $"{(chat ? "top_logprobs" : "logprobs")} must be between 0 and {GenerationOptions.MaximumAlternatives}.");
        // Not part of OpenAI's interface: everything the page needs to show the model at work.
        var inside = Flag(request, "inside");

        var options = new GenerationOptions
        {
            MaxNewTokens = Number(request, "max_completion_tokens") ?? Number(request, "max_tokens") ?? 200,
            Temperature = Decimal(request, "temperature") ?? 0.8,
            TopP = Decimal(request, "top_p") ?? 1.0,
            TopK = Number(request, "top_k") ?? 50,
            Seed = Number(request, "seed"),
            Stop = Strings(request, "stop"),
            // One is the least that makes the model report how likely its own choice was.
            Alternatives = Math.Max(reported is null ? 0 : Math.Max(reported.Value, 1), inside ? InsideAlternatives : 0),
            Attention = inside,
        };
        options.Validate();
        var stream = request.TryGetProperty("stream", out var streaming) && streaming.ValueKind == JsonValueKind.True;
        var id = (chat ? "chatcmpl-" : "cmpl-") + Guid.NewGuid().ToString("N");
        var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var kind = chat ? "chat.completion" : "text_completion";

        await _oneAtATime.WaitAsync(cancellation);
        try
        {
            var run = generator.Start(prompt, options, cancellation);
            var offset = prompt.Length;

            // What goes beside a run of text: OpenAI's logprobs if they were asked for, and the page's extras.
            void Describe(Dictionary<string, object?> choice, IReadOnlyList<TokenStep> steps, bool first)
            {
                if (reported is { } top) choice["logprobs"] = chat ? ChatLogprobs(steps, top) : TextLogprobs(steps, top, ref offset);
                if (!inside) return;
                var seen = new Dictionary<string, object?> { ["tokens"] = steps.Select(Inside).ToArray() };
                if (first) seen["prompt"] = run.PromptPieces;
                choice["inside"] = seen;
            }

            if (!stream)
            {
                var written = run.Written.ToList();
                var text = string.Concat(written.Select(piece => piece.Text));
                var choice = new Dictionary<string, object?> { ["index"] = 0 };
                if (chat) choice["message"] = new { role = "assistant", content = text };
                else choice["text"] = text;
                Describe(choice, [.. written.SelectMany(piece => piece.Steps)], first: true);
                choice["finish_reason"] = run.FinishReason;
                await WriteJsonAsync(context.Response, 200, new { id, @object = kind, created, model = modelName, choices = new[] { choice }, usage = Usage(run) }, cancellation);
                return;
            }

            // Server-sent events: one "data:" line per piece, so the caller can show text as it is written.
            var response = context.Response;
            response.StatusCode = 200;
            response.ContentType = "text/event-stream; charset=utf-8";
            response.Headers["Cache-Control"] = "no-cache";
            response.SendChunked = true;
            if (chat) await SendAsync(new Dictionary<string, object?> { ["index"] = 0, ["delta"] = new { role = "assistant", content = "" } });
            var firstPiece = true;
            foreach (var piece in run.Written)
            {
                var choice = new Dictionary<string, object?> { ["index"] = 0 };
                if (chat) choice["delta"] = new { content = piece.Text };
                else choice["text"] = piece.Text;
                Describe(choice, piece.Steps, firstPiece);
                firstPiece = false;
                await SendAsync(choice);
            }
            var last = new Dictionary<string, object?> { ["index"] = 0 };
            if (chat) last["delta"] = new { };
            else last["text"] = "";
            last["finish_reason"] = run.FinishReason;
            await SendAsync(last);
            await response.OutputStream.WriteAsync("data: [DONE]\n\n"u8.ToArray(), cancellation);
            response.Close();

            async Task SendAsync(Dictionary<string, object?> choice)
            {
                var chunk = new { id, @object = chat ? "chat.completion.chunk" : kind, created, model = modelName, choices = new[] { choice } };
                await response.OutputStream.WriteAsync(Encoding.UTF8.GetBytes($"data: {JsonSerializer.Serialize(chunk, Json)}\n\n"), cancellation);
                await response.OutputStream.FlushAsync(cancellation);
            }
        }
        finally
        {
            _oneAtATime.Release();
        }
    }

    /// <summary>How many rival tokens the page is given for each one written.</summary>
    private const int InsideAlternatives = 6;

    /// <summary>OpenAI gives the logarithm of a probability, and -9999 for one that is as good as nothing.</summary>
    private static double Log(double probability) => probability > 0 ? Math.Max(Math.Log(probability), -9999) : -9999;

    private int[] Bytes(int token) => [.. generator.Tokenizer.BytesOf(token).ToArray().Select(value => (int)value)];

    private object ChatLogprobs(IReadOnlyList<TokenStep> steps, int top) => new
    {
        content = steps.Select(step => new
        {
            token = step.Text,
            logprob = Log(step.Probability),
            bytes = Bytes(step.Token),
            top_logprobs = step.Alternatives.Take(top).Select(other => new { token = other.Text, logprob = Log(other.Probability), bytes = Bytes(other.Token) }).ToArray(),
        }).ToArray(),
    };

    /// <param name="offset">Where the next token starts, counted in characters from the start of the prompt.</param>
    private static object TextLogprobs(IReadOnlyList<TokenStep> steps, int top, ref int offset)
    {
        var offsets = new int[steps.Count];
        var rivals = new Dictionary<string, double>[steps.Count];
        for (var index = 0; index < steps.Count; index++)
        {
            offsets[index] = offset;
            offset += steps[index].Text.Length;
            rivals[index] = [];
            // Two tokens can read the same when one is half a character. The likelier is kept.
            foreach (var other in steps[index].Alternatives.Take(top)) rivals[index].TryAdd(other.Text, Log(other.Probability));
        }
        return new
        {
            tokens = steps.Select(step => step.Text).ToArray(),
            token_logprobs = steps.Select(step => Log(step.Probability)).ToArray(),
            top_logprobs = rivals,
            text_offset = offsets,
        };
    }

    private static object Inside(TokenStep step) => new
    {
        text = step.Text,
        p = Math.Round(step.Probability, 4),
        position = step.Position,
        others = step.Alternatives.Select(other => new object[] { other.Text, Math.Round(other.Probability, 4) }).ToArray(),
        looked = step.Looked.Select(look => new object[] { look.Position, Math.Round(look.Share, 3) }).ToArray(),
    };

    private static bool Flag(JsonElement request, string name) =>
        request.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.True;

    private static object Usage(GenerationRun run) =>
        new { prompt_tokens = run.PromptTokens, completion_tokens = run.CompletionTokens, total_tokens = run.PromptTokens + run.CompletionTokens };

    private static string TextPrompt(JsonElement request)
    {
        if (!request.TryGetProperty("prompt", out var prompt)) throw new ApiException(400, "invalid_request_error", "prompt is required.");
        return prompt.ValueKind switch
        {
            JsonValueKind.String => prompt.GetString()!,
            JsonValueKind.Array when prompt.GetArrayLength() == 1 && prompt[0].ValueKind == JsonValueKind.String => prompt[0].GetString()!,
            _ => throw new ApiException(400, "invalid_request_error", "prompt must be one string."),
        };
    }

    /// <summary>
    /// This is a model that continues text, not one trained on conversations, so a chat is laid out
    /// as plain text, one message per line, and the model carries on from the end.
    /// </summary>
    private static string ChatPrompt(JsonElement request)
    {
        if (!request.TryGetProperty("messages", out var messages) || messages.ValueKind != JsonValueKind.Array || messages.GetArrayLength() == 0)
            throw new ApiException(400, "invalid_request_error", "messages must be a list with at least one message.");

        var lines = new List<string>();
        foreach (var message in messages.EnumerateArray())
        {
            if (message.ValueKind != JsonValueKind.Object || !message.TryGetProperty("content", out var content))
                throw new ApiException(400, "invalid_request_error", "Every message needs content.");
            lines.Add(content.ValueKind switch
            {
                JsonValueKind.String => content.GetString()!,
                JsonValueKind.Array => string.Concat(content.EnumerateArray()
                    .Where(part => part.TryGetProperty("text", out _))
                    .Select(part => part.GetProperty("text").GetString())),
                _ => throw new ApiException(400, "invalid_request_error", "Message content must be text."),
            });
        }
        return string.Join("\n", lines);
    }

    private static int? Number(JsonElement request, string name) =>
        request.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number
            ? value.TryGetInt32(out var number) ? number : throw new ApiException(400, "invalid_request_error", $"{name} must be a whole number.")
            : null;

    private static double? Decimal(JsonElement request, string name) =>
        request.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number ? value.GetDouble() : null;

    private static string[] Strings(JsonElement request, string name)
    {
        if (!request.TryGetProperty(name, out var value)) return [];
        return value.ValueKind switch
        {
            JsonValueKind.Null => [],
            JsonValueKind.String => [value.GetString()!],
            JsonValueKind.Array => [.. value.EnumerateArray().Select(item => item.GetString() ?? "")],
            _ => throw new ApiException(400, "invalid_request_error", $"{name} must be a string or a list of strings."),
        };
    }

    private static Task WriteJsonAsync(HttpListenerResponse response, int status, object payload, CancellationToken cancellation) =>
        WriteAsync(response, status, "application/json; charset=utf-8", JsonSerializer.Serialize(payload, Json), cancellation);

    private static async Task WriteAsync(HttpListenerResponse response, int status, string contentType, string body, CancellationToken cancellation)
    {
        var bytes = Encoding.UTF8.GetBytes(body);
        response.StatusCode = status;
        response.ContentType = contentType;
        response.ContentLength64 = bytes.Length;
        await response.OutputStream.WriteAsync(bytes, cancellation);
        response.Close();
    }

    private static async Task TryWriteErrorAsync(HttpListenerResponse response, int status, string code, string message)
    {
        try
        {
            await WriteJsonAsync(response, status, new { error = new { message, type = status >= 500 ? "server_error" : "invalid_request_error", code } }, CancellationToken.None);
        }
        catch
        {
            try { response.Abort(); } catch { }
        }
    }

    private static readonly Lazy<string> Page = new(() =>
    {
        using var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("FrontierForge.Serving.Page.html")
            ?? throw new InvalidOperationException("The built-in page is missing from this build.");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return Style.HouseStyle.Apply(reader.ReadToEnd());
    });

    private sealed class ApiException(int status, string code, string message) : Exception(message)
    {
        public int Status { get; } = status;
        public string Code { get; } = code;
    }
}
