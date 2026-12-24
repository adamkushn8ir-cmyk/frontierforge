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
}
