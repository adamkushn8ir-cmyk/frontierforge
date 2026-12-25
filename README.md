# FrontierForge

[![Tests](https://github.com/adamkushn8ir-cmyk/frontierforge/actions/workflows/tests.yml/badge.svg)](https://github.com/adamkushn8ir-cmyk/frontierforge/actions/workflows/tests.yml)

**Train your own language model from nothing, on your own text, then use it like any other. Written in C#.**

<img src="docs/images/writing.webp" alt="Typing ROMEO: into the FrontierForge page and pressing Continue. The model writes a speech, each piece of it brighter or dimmer. Hovering a piece lights up the earlier pieces the model was looking at. Clicking the word was shows it nearly wrote is instead, at 29 percent. Picking is rewrites the rest of the play from there" width="100%">

That is a model with 1.9 million parameters, writing in the browser. It started as random numbers, read one megabyte of Shakespeare for 40 minutes on two CPU cores, and learned what a play looks like: a name in capitals, a colon, lines of about the right length.

And you can see inside it. Every piece it writes is brighter the surer it was. Hover one and the earlier pieces it was looking at light up. Click one to see what it nearly wrote instead, pick a different one, and the play goes another way from there.

It is not good writing. But nothing here is borrowed: there is no pretrained model and no call to anyone's API. Every part, from cutting text into tokens to serving the result, is in this repository and is tested.

## Try it in a minute

The trained model is in the repository, so there is nothing to train first. You need the [.NET 10 SDK](https://dotnet.microsoft.com/download).

```bash
git clone https://github.com/adamkushn8ir-cmyk/frontierforge.git
cd frontierforge
dotnet run --project src/FrontierForge -- serve --model models/shakespeare
```

Open <http://localhost:5050>, type the start of a line, and press **Continue**.

## Use it from anything that talks to OpenAI

`serve` speaks the same web interface as OpenAI's API, including streaming. Point existing code at it by changing one address:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5050/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="shakespeare",
    messages=[{"role": "user", "content": "ROMEO:"}],
    max_tokens=60,
)
print(reply.choices[0].message.content)
```

Ask for `logprobs` and you get the model's probabilities for each token and its rivals, in the shape OpenAI's tools expect:

```python
reply = client.chat.completions.create(
    model="shakespeare", messages=[{"role": "user", "content": "ROMEO:"}],
    max_tokens=6, logprobs=True, top_logprobs=3,
)
for token in reply.choices[0].logprobs.content:
    print(repr(token.token), [other.token for other in token.top_logprobs])
```

This was checked against the real `openai` Python package: listing models, completions, chat, streaming for both, and logprobs for all three.

## See what it was thinking

<img src="docs/images/inside.webp" alt="The page with one word, was, picked out. A list under it shows what the model could have written there: is at 29 percent, be at 15, we at 7, was at 5, which is the one it wrote. Earlier words in the line are lit to show where it was looking" width="100%">

A language model never writes a word. It gives every possible next piece a probability, and something else picks one. Most tools throw that away. This page keeps it:

- **Brighter is surer.** After "ROMEO:" a new line is all but certain, at 99.95%. The first word of the speech could be almost anything.
- **Click a piece** to see the others it was weighing up, likeliest first. Above, it wrote "was" when it thought "is" nearly six times more likely. That is what the Risk slider does: it lets a long shot through now and then.
- **Pick a different one** and everything after it is written again from there.
- **Hover a piece** and the earlier pieces it was looking at light up. That is the model's attention, averaged over its layers. It shows what fed into the choice. It does not show why.

The numbers are the model's own, before Risk or anything else touched them, and watching changes nothing about what gets written. Both are tested.

## Train it on your own writing

Put `.txt`, `.md`, `.csv` or `.jsonl` files in a folder, then:

```bash
dotnet run -c Release --project src/FrontierForge -- prepare --config configs/shakespeare.json --input my-text/
dotnet run -c Release --project src/FrontierForge -- train   --config configs/shakespeare.json
dotnet run -c Release --project src/FrontierForge -- serve   --model  checkpoints/shakespeare
```

`./scripts/run-shakespeare.sh` does the whole Shakespeare run from nothing, including fetching the plays.

New to all this? The [step-by-step guide](docs/MAC-GUIDE.md) starts from installing .NET.

## Watching it learn

<img src="docs/images/training.webp" alt="The training report for the Shakespeare model: 4,000 steps, best held-out error 2.96 at step 2,000. A chart shows error on the training text falling the whole way while error on unseen text levels off. Underneath, what the model wrote at steps 250, 500 and 750, each more like a play than the last" width="100%">

`report` writes this page for any run. The two lines are the point of it.

The green line is error on the text the model trains on. It keeps falling, because a model can always memorise. The blue line is error on the last 5% of the plays, which it never trains on. That one levels off at step 2,000: from there the model is learning the plays by heart, not learning to write. The checkpoint from step 2,000 is the one that was kept.

## What is in it

```mermaid
flowchart LR
    T([Your text]) --> K[Learn a tokenizer<br>cut text into pieces]
    K --> E[Embeddings]
    E --> A
    subgraph X [" Transformer block × 4 "]
      A[Attention with<br>rotary positions] --> F[Gated<br>feed-forward]
    end
    F --> L[A score for<br>every next token]
    L -->|training| G[How wrong was it?<br>Nudge every number]
    G -.-> E
    L -->|writing| W([Pick one, repeat])
    W --> S[OpenAI-compatible<br>server]
```

| Part | What it does | File |
|---|---|---|
| Tokenizer | Learns byte-pair encoding from your text. Common words become one token | [`BpeTrainer.cs`](src/FrontierForge/Tokenization/BpeTrainer.cs) |
| Model | The parts current open models use: rotary positions, RMS normalisation, a gated feed-forward layer | [`Transformer.cs`](src/FrontierForge/Model/Transformer.cs) |
| Training | AdamW, warm-up and cosine decay, clipping. Scores itself on held-back text and keeps the best checkpoint | [`Trainer.cs`](src/FrontierForge/Training/Trainer.cs) |
| Resuming | A run that is stopped and resumed ends with exactly the weights it would have had | [`TokenDataset.cs`](src/FrontierForge/Data/TokenDataset.cs) |
| Writing | Temperature, top-k, top-p, stop sequences, and a seed for repeatable output | [`TextGenerator.cs`](src/FrontierForge/Inference/TextGenerator.cs) |
| Cache | Each layer keeps what it worked out, so a new token costs one position of work | [`Transformer.cs`](src/FrontierForge/Model/Transformer.cs) |
| Inside view | For every token: how sure the model was, what else it nearly wrote, and where it was looking | [`Sampler.cs`](src/FrontierForge/Inference/Sampler.cs) |
| Server | OpenAI's completions and chat interface, streaming, logprobs, and the page above | [`OpenAiServer.cs`](src/FrontierForge/Serving/OpenAiServer.cs) |
| Report | One HTML page per run: the curves and what the model wrote along the way | [`RunReport.cs`](src/FrontierForge/Reporting/RunReport.cs) |
| Several processes | Copies of the model train together and average what they learn | [`GradientReducer.cs`](src/FrontierForge/Training/GradientReducer.cs) |

[TorchSharp](https://github.com/dotnet/TorchSharp) supplies the tensors, the automatic gradients and the plain linear layers. [How it works](docs/HOW-IT-WORKS.md) goes through each part in plain words.

## Measured

On the two CPU cores it was trained on:

| | |
|---|---:|
| Parameters | 1,869,504 |
| Size on disk | 7.5 MB |
| Training speed | about 8,000 tokens a second |
| Writing speed | 510 to 730 tokens a second |
| Writing speed while being watched | the same, within the noise |
| Writing speed without the cache | 150 to 180 tokens a second |
| Error on unseen text | 2.19 bits per byte |

```bash
dotnet run -c Release --project src/FrontierForge -- bench    --model models/shakespeare
dotnet run -c Release --project src/FrontierForge -- evaluate --model models/shakespeare --input some-text.txt
```

`evaluate` scores a model on any text. Bits per byte can be compared between models that cut text into tokens differently, which error per token cannot.

## How far it scales

The same code describes much bigger models. `estimate` works out what one would need without trying to build it:

| Config | Parameters | Size of the model | Memory to train it (rough) |
|---|---:|---:|---:|
| `mac-demo` | 422,912 | 826 KiB | 6.45 MiB |
| `shakespeare` | 1,869,504 | 3.57 MiB | 28.53 MiB |
| `tiny` | 10,721,280 | 20.45 MiB | 163.59 MiB |
| `124m` | 148,301,600 | 282.86 MiB | 2.21 GiB |
| `7b` | 7,377,948,672 | 13.74 GiB | 109.94 GiB |
| `70b` | 73,003,590,144 | 135.98 GiB | 1.06 TiB |
| `405b` | 406,386,327,552 | 756.95 GiB | 5.91 TiB |

Sizes are at 16 bits a number, which is how large models are stored. Only the first three are things you would train on one computer. Training across processes works and is tested, but it shares gradients through files, so it is there to show the idea and not to be fast. [FRONTIER-SCALE.md](docs/FRONTIER-SCALE.md) sets out what a real cluster would need.

## Tests

```bash
dotnet test
```

The 81 tests go after the things that are easy to get quietly wrong:

- the model cannot see the words it is being asked to predict
- the cache gives the same scores as working everything out again
- stopping and resuming gives the same model as never stopping
- the tokenizer gives back exactly the text it was given, emoji included
- the held-back text never reaches training, not even through the tokenizer
- two processes training together end with identical weights
- streamed pieces add up to exactly the unstreamed text
- the probabilities reported are the model's own, whatever the settings then did
- where it looked always adds up to one and never points forwards
- watching writes exactly the same text as not watching
- a trained model still knows its text after being saved and loaded

## Worth knowing

A language model repeats patterns from what it read. It can make things up, and it can recite its training text. Only train on text you are allowed to use.

Keep `serve` on your own computer, or start it with `--api-key` and a long random key.

The Shakespeare text is in the public domain and is fetched by the script, not stored here.

[MIT licence](LICENSE.txt). Third-party notices are in [NOTICE.txt](NOTICE.txt).

The typefaces are Figtree, Barlow Condensed and Geist Mono, each under the SIL Open Font License: [FONTS.txt](FONTS.txt).

---

<sub>More of my projects, all built to the same look: [Nightshift](https://github.com/adamkushn8ir-cmyk/nightshift) · [Lodestone](https://github.com/adamkushn8ir-cmyk/lodestone) · [Yardstick](https://github.com/adamkushn8ir-cmyk/yardstick) · [Offline Chatbot](https://github.com/adamkushn8ir-cmyk/offline-chatbot) · [Tidemark](https://github.com/adamkushn8ir-cmyk/tidemark) · [Baseline Studio](https://github.com/adamkushn8ir-cmyk/baseline-studio)</sub>
