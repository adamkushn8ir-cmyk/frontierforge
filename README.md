# FrontierForge

[![Tests](https://github.com/adamkushn8ir-cmyk/frontierforge/actions/workflows/tests.yml/badge.svg)](https://github.com/adamkushn8ir-cmyk/frontierforge/actions/workflows/tests.yml)

**A small language model, built from the ground up in C#. This is it learning to write.**

<img src="docs/images/learning.webp" alt="The model's writing at each stage of training: random symbols at step 0, broken words at step 100, and recognisable sentences by step 600, with its error falling from 5.16 to 0.21" width="100%">

That's a real run on two CPU cores. Each time, a saved copy of the model was asked to carry on from *"Once upon a time"*. It starts as random numbers, reads seven short stories over and over, and 20 seconds later it's writing about a cat and a lamp.

It isn't good writing. It has 435,840 parameters and has read about 4,000 characters in its life. But nothing here is borrowed: there's no pretrained model and no call to anyone's API.

## What's in it

```mermaid
flowchart LR
    T([Text]) --> B[Bytes to<br>numbers]
    B --> E[Embeddings]
    E --> A
    subgraph X [" Transformer block, twice "]
      A[Causal<br>self-attention] --> F[Feed-forward]
    end
    F --> L[A score for<br>every next byte]
    L -->|training| G[How wrong was it?<br>Nudge every number]
    G -.-> E
    L -->|writing| W([Pick one, repeat])
```

| Part | File |
|---|---|
| Text to numbers, one token per byte, so any language works | [`Utf8ByteTokenizer.cs`](src/FrontierForge/Tokenization/Utf8ByteTokenizer.cs) |
| The model itself | [`DecoderOnlyTransformer.cs`](src/FrontierForge/Model/DecoderOnlyTransformer.cs) |
| Training: AdamW, warm-up and cosine learning rate, gradient accumulation and clipping | [`Trainer.cs`](src/FrontierForge/Training/Trainer.cs) |
| Splitting training across processes | [`GradientReducer.cs`](src/FrontierForge/Training/GradientReducer.cs) |
| Writing text, with temperature and top-k | [`TextGenerator.cs`](src/FrontierForge/Inference/TextGenerator.cs) |
| A small web server for a trained model | [`InferenceServer.cs`](src/FrontierForge/Inference/InferenceServer.cs) |

[TorchSharp](https://github.com/dotnet/TorchSharp) supplies the tensors, the automatic gradients and the standard layers. [How it works](docs/HOW-IT-WORKS.md) goes through each part in plain words, with the lines of code that matter.

## Train it yourself

You need the [.NET 10 SDK](https://dotnet.microsoft.com/download). It runs on Windows and Linux (x64), and on Macs with an Apple chip.

```bash
git clone https://github.com/adamkushn8ir-cmyk/frontierforge.git
cd frontierforge

dotnet run --project src/FrontierForge -- prepare  --config configs/mac-demo.json --input data/raw
dotnet run --project src/FrontierForge -- train    --config configs/mac-demo.json
dotnet run --project src/FrontierForge -- generate --config configs/mac-demo.json \
  --checkpoint checkpoints/frontierforge-mac-demo-step-0000000600.dat \
  --prompt "Once upon a time" --tokens 80
```

To train it on your own writing, put `.txt`, `.md`, `.csv` or `.jsonl` files in `data/raw` and run the same three commands.

New to all this? The [step-by-step guide](docs/MAC-GUIDE.md) starts from installing .NET and covers the common problems.

## How far it scales

The same code describes much bigger models. `estimate` works out what one would need without trying to build it:

```bash
dotnet run --project src/FrontierForge -- estimate --config configs/7b.json
```

| Config | Parameters | Size of the model | Memory to train it (rough) |
|---|---:|---:|---:|
| `mac-demo` | 435,840 | 851.25 KiB | 6.65 MiB |
| `tiny` | 10,824,576 | 20.65 MiB | 165.17 MiB |
| `124m` | 123,959,200 | 236.43 MiB | 1.85 GiB |
| `7b` | 7,266,193,408 | 13.53 GiB | 108.27 GiB |
| `70b` | 72,805,591,552 | 135.61 GiB | 1.06 TiB |
| `405b` | 406,155,378,688 | 756.52 GiB | 5.91 TiB |

Only the first two are things you'd train on one computer. Training across processes works and is tested, but it shares gradients through files, so it's there to show the idea and not to be fast. [FRONTIER-SCALE.md](docs/FRONTIER-SCALE.md) sets out what a real cluster would need.

## Tests

```bash
dotnet test
```

The 14 tests go after the things that are easy to get quietly wrong:

- the model can't see the words it's being asked to predict
- the size estimate matches the real model
- no text is lost while it's being prepared
- a trained model still knows its text after being saved and loaded

## Worth knowing

A language model repeats patterns from what it read. It can make things up, and it can recite its training text. Only train on text you're allowed to use, and don't put the web server on the internet: it has no login.

[MIT licence](LICENSE.txt). Third-party notices are in [NOTICE.txt](NOTICE.txt).
