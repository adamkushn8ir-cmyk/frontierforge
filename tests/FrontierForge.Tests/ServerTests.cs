using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Text.Json;
using FrontierForge.Inference;
using FrontierForge.Serving;
using FrontierForge.Tokenization;

namespace FrontierForge.Tests;

public sealed class ServerTests : IAsyncLifetime
{
    private readonly CancellationTokenSource _stop = new();
    private readonly Model.DecoderOnlyTransformer _model = Small.Untrained();
    private readonly HttpClient _client = new();
    private Task _server = Task.CompletedTask;

    public Task InitializeAsync()
    {
        _client.BaseAddress = new Uri(Start(apiKey: null, out _server));
        return Task.CompletedTask;
    }

    public async Task DisposeAsync()
    {
        _stop.Cancel();
        await _server;
        _client.Dispose();
        _model.Dispose();
    }

    private string Start(string? apiKey, out Task running)
    {
        using var probe = new TcpListener(IPAddress.Loopback, 0);
        probe.Start();
        var address = $"http://127.0.0.1:{((IPEndPoint)probe.LocalEndpoint).Port}/";
        probe.Stop();
        running = new OpenAiServer(new TextGenerator(_model, new Utf8ByteTokenizer()), "test-model", apiKey).RunAsync(address, _stop.Token);
        return address;
    }

    private static object Completion(bool stream = false) => new { prompt = "abc", max_tokens = 24, temperature = 1.0, seed = 4, stream };

    [Fact]
    public async Task TheModelsList_NamesTheModel()
    {
        var models = await _client.GetFromJsonAsync<JsonElement>("v1/models");

        Assert.Equal("test-model", models.GetProperty("data")[0].GetProperty("id").GetString());
    }

    [Fact]
    public async Task ACompletion_ComesBackInTheShapeOpenAiToolsExpect()
    {
        var response = await _client.PostAsJsonAsync("v1/completions", Completion());
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("text_completion", body.GetProperty("object").GetString());
        Assert.Equal("length", body.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
        Assert.Equal(3, body.GetProperty("usage").GetProperty("prompt_tokens").GetInt32());
        Assert.Equal(24, body.GetProperty("usage").GetProperty("completion_tokens").GetInt32());
        Assert.Equal(27, body.GetProperty("usage").GetProperty("total_tokens").GetInt32());
    }

    [Fact]
    public async Task StreamedPieces_AddUpToExactlyTheUnstreamedText()
    {
        var whole = (await (await _client.PostAsJsonAsync("v1/completions", Completion())).Content.ReadFromJsonAsync<JsonElement>())
            .GetProperty("choices")[0].GetProperty("text").GetString();

        var response = await _client.PostAsJsonAsync("v1/completions", Completion(stream: true));
        var events = (await response.Content.ReadAsStringAsync()).Split("\n\n", StringSplitOptions.RemoveEmptyEntries);

        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        Assert.Equal("data: [DONE]", events[^1]);
        var pieces = events[..^1].Select(line => JsonDocument.Parse(line["data: ".Length..]).RootElement.GetProperty("choices")[0]).ToArray();
        Assert.Equal(whole, string.Concat(pieces.Select(choice => choice.GetProperty("text").GetString())));
        Assert.Equal("length", pieces[^1].GetProperty("finish_reason").GetString());
    }

    [Fact]
    public async Task AChat_GetsAnAssistantMessageBack()
    {
        var request = new { messages = new[] { new { role = "system", content = "Be brief." }, new { role = "user", content = "Hello" } }, max_tokens = 10, seed = 1 };

        var body = await (await _client.PostAsJsonAsync("v1/chat/completions", request)).Content.ReadFromJsonAsync<JsonElement>();

        Assert.Equal("chat.completion", body.GetProperty("object").GetString());
        Assert.Equal("assistant", body.GetProperty("choices")[0].GetProperty("message").GetProperty("role").GetString());
        // "Be brief." and "Hello" on two lines.
        Assert.Equal(15, body.GetProperty("usage").GetProperty("prompt_tokens").GetInt32());
    }

    [Theory]
    [InlineData("""{ "max_tokens": 5 }""", "prompt is required")]
    [InlineData("""{ "prompt": "a", "max_tokens": 0 }""", "max_tokens")]
    [InlineData("""{ "prompt": "a", "temperature": 9 }""", "temperature")]
    [InlineData("""[1, 2]""", "JSON object")]
    [InlineData("""not json""", "")]
    public async Task ABadRequest_IsRefusedWithAReason(string json, string reason)
    {
        var response = await _client.PostAsync("v1/completions", new StringContent(json, System.Text.Encoding.UTF8, "application/json"));
        var error = (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
        Assert.Contains(reason, error.GetProperty("message").GetString());
        Assert.DoesNotContain("(Parameter", error.GetProperty("message").GetString());
    }

    [Fact]
    public async Task WithAnApiKeySet_RequestsWithoutItAreTurnedAway()
    {
        using var client = new HttpClient { BaseAddress = new Uri(Start(apiKey: "let-me-in", out var running)) };

        var refused = await client.PostAsJsonAsync("v1/completions", Completion());
        client.DefaultRequestHeaders.Authorization = new("Bearer", "let-me-in");
        var allowed = await client.PostAsJsonAsync("v1/completions", Completion());

        Assert.Equal(HttpStatusCode.Unauthorized, refused.StatusCode);
        Assert.Equal(HttpStatusCode.OK, allowed.StatusCode);
        Assert.False(running.IsCompleted);
    }

    [Fact]
    public async Task ThePage_AndAnUnknownAddress()
    {
        var page = await _client.GetAsync("");
        var missing = await _client.GetAsync("v1/nothing-here");

        var html = await page.Content.ReadAsStringAsync();
        Assert.Contains("<title>FrontierForge</title>", html);
        Assert.Contains("--surface-1:#071d16", html);
        Assert.DoesNotContain("/*! house.css */", html);
        Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
    }

    [Fact]
    public async Task AChat_AskedForLogprobs_GetsThemInOpenAisShape()
    {
        var response = await _client.PostAsJsonAsync("v1/chat/completions", new
        {
            messages = new[] { new { role = "user", content = "abc" } }, max_tokens = 10, seed = 4, logprobs = true, top_logprobs = 3,
        });
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();

        var content = body.GetProperty("choices")[0].GetProperty("logprobs").GetProperty("content");
        Assert.Equal(10, content.GetArrayLength());
        Assert.All(content.EnumerateArray(), token =>
        {
            Assert.True(token.GetProperty("logprob").GetDouble() <= 0);
            Assert.Equal(JsonValueKind.String, token.GetProperty("token").ValueKind);
            Assert.Equal(1, token.GetProperty("bytes").GetArrayLength());
            Assert.Equal(3, token.GetProperty("top_logprobs").GetArrayLength());
            Assert.True(token.GetProperty("top_logprobs")[0].GetProperty("logprob").GetDouble() >= token.GetProperty("top_logprobs")[2].GetProperty("logprob").GetDouble());
        });
        Assert.False(body.GetProperty("choices")[0].TryGetProperty("inside", out _));
    }

    [Fact]
    public async Task ACompletion_AskedForLogprobs_GetsTheOlderShape_WithOffsetsCountedFromThePrompt()
    {
        var response = await _client.PostAsJsonAsync("v1/completions", new { prompt = "abc", max_tokens = 8, seed = 4, logprobs = 2 });
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();

        var logprobs = body.GetProperty("choices")[0].GetProperty("logprobs");
        Assert.Equal(8, logprobs.GetProperty("tokens").GetArrayLength());
        Assert.Equal(8, logprobs.GetProperty("token_logprobs").GetArrayLength());
        Assert.Equal(8, logprobs.GetProperty("top_logprobs").GetArrayLength());
        Assert.Equal(3, logprobs.GetProperty("text_offset")[0].GetInt32());
        Assert.All(logprobs.GetProperty("top_logprobs").EnumerateArray(), rivals => Assert.InRange(rivals.EnumerateObject().Count(), 1, 2));
    }

    [Fact]
    public async Task WithoutBeingAsked_NothingExtraIsSent()
    {
        var body = await (await _client.PostAsJsonAsync("v1/completions", Completion())).Content.ReadFromJsonAsync<JsonElement>();
        var chat = await (await _client.PostAsJsonAsync("v1/chat/completions", new { messages = new[] { new { role = "user", content = "abc" } }, max_tokens = 4, top_logprobs = 3 })).Content.ReadFromJsonAsync<JsonElement>();

        Assert.False(body.GetProperty("choices")[0].TryGetProperty("logprobs", out _));
        Assert.False(body.GetProperty("choices")[0].TryGetProperty("inside", out _));
        // top_logprobs means nothing unless logprobs is true, as with OpenAI.
        Assert.False(chat.GetProperty("choices")[0].TryGetProperty("logprobs", out _));
    }

    [Fact]
    public async Task TheInsideView_Streams_ThePromptsPiecesOnce_ThenEveryTokenWithItsRivalsAndWhereItLooked()
    {
        var response = await _client.PostAsJsonAsync("v1/completions", new { prompt = "abc", max_tokens = 24, temperature = 1.0, seed = 4, stream = true, inside = true });
        var events = (await response.Content.ReadAsStringAsync()).Split("\n\n", StringSplitOptions.RemoveEmptyEntries)
            .Select(line => line["data: ".Length..]).Where(data => data != "[DONE]")
            .Select(data => JsonDocument.Parse(data).RootElement.GetProperty("choices")[0]).ToList();
        var plain = await (await _client.PostAsJsonAsync("v1/completions", Completion())).Content.ReadFromJsonAsync<JsonElement>();

        var seen = events.Where(choice => choice.TryGetProperty("inside", out _)).Select(choice => choice.GetProperty("inside")).ToList();
        var tokens = seen.SelectMany(inside => inside.GetProperty("tokens").EnumerateArray()).ToList();

        Assert.Equal(["a", "b", "c"], seen[0].GetProperty("prompt").EnumerateArray().Select(piece => piece.GetString()));
        Assert.All(seen.Skip(1), inside => Assert.False(inside.TryGetProperty("prompt", out _)));
        Assert.Equal(Enumerable.Range(3, 24), tokens.Select(token => token.GetProperty("position").GetInt32()));
        Assert.All(tokens, token =>
        {
            Assert.InRange(token.GetProperty("p").GetDouble(), 0, 1);
            Assert.Equal(6, token.GetProperty("others").GetArrayLength());
            Assert.All(token.GetProperty("looked").EnumerateArray(), look => Assert.True(look[0].GetInt32() < token.GetProperty("position").GetInt32()));
        });
        // Watching changes nothing about what is written.
        Assert.Equal(plain.GetProperty("choices")[0].GetProperty("text").GetString(), string.Concat(events.Select(choice => choice.GetProperty("text").GetString())));
    }

    [Fact]
    public async Task TooManyRivals_IsRefusedWithTheReason()
    {
        var response = await _client.PostAsJsonAsync("v1/chat/completions", new { messages = new[] { new { role = "user", content = "abc" } }, logprobs = true, top_logprobs = 99 });
        var body = await response.Content.ReadFromJsonAsync<JsonElement>();

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("top_logprobs must be between 0 and 20", body.GetProperty("error").GetProperty("message").GetString());
    }
}
