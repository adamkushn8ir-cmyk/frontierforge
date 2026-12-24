# FrontierForge

[![Tests](https://github.com/adamkushn8ir-cmyk/frontierforge/actions/workflows/tests.yml/badge.svg)](https://github.com/adamkushn8ir-cmyk/frontierforge/actions/workflows/tests.yml)

A small language model built from the ground up in C#: the tokeniser, the transformer, the training loop, text generation and a local web server.

The demo model has 435,840 parameters and starts as random numbers. After about 20 seconds of training on a laptop-class CPU it writes this:

```text
Once upon a time the lamp was lit, and every night it shone. The road was dark and not many
people and the sky was lataysy. He looked at the clock and he was happy.
```

Half of that is remembered from the seven short stories it was trained on and half is its own invention, "lataysy" included. That is what learning from 4,000 characters looks like.

## How it works

| Part | File |
|---|---|
| Text to numbers, one token per byte, so any language works | [`Utf8ByteTokenizer.cs`](src/FrontierForge/Tokenization/Utf8ByteTokenizer.cs) |
| The model: embeddings, causal self-attention, feed-forward blocks | [`DecoderOnlyTransformer.cs`](src/FrontierForge/Model/DecoderOnlyTransformer.cs) |
| Training: AdamW, warm-up and cosine learning rate, gradient accumulation and clipping | [`Trainer.cs`](src/FrontierForge/Training/Trainer.cs) |
| Splitting training across processes | [`GradientReducer.cs`](src/FrontierForge/Training/GradientReducer.cs) |
| Writing text with temperature and top-k | [`TextGenerator.cs`](src/FrontierForge/Inference/TextGenerator.cs) |

[TorchSharp](https://github.com/dotnet/TorchSharp) supplies the tensors, automatic gradients and standard layers.

It does not call any ready-made AI for answers. The model starts with random numbers, reads the text you give it, and learns to guess what text might come next.

Think of it like teaching a robot to write by letting it read lots of examples.

## Read this first

The small demo can run on a modern Mac.

A giant model like a 7B, 70B, or 405B model cannot be trained on one Mac. Those models need many expensive computers working together. The large configuration files are included so you can study their sizes and later move the project to a computer cluster.

Also, a newly trained model does not automatically know facts, think like a person, or always give correct answers. It only learns patterns from its training text.

## Which computer works?

Windows and Linux on x64 work with the `dotnet` commands below. The helper scripts are for Mac.

Use a Mac with an Apple chip, such as:

- M1
- M2
- M3
- M4
- A newer Apple chip

The current TorchSharp package does not support Intel Macs.

Microsoft has stopped supporting the old **Visual Studio for Mac** app. On a Mac, use **Visual Studio Code** with the **C# Dev Kit** extension. It still opens and builds this normal C# solution.

## What you need to install

1. **.NET 10 SDK for macOS Arm64**
2. **Visual Studio Code for Mac**
3. The **C# Dev Kit** extension inside Visual Studio Code

Make sure you install the **SDK**, not only the runtime. The SDK is the toolbox used to build C# programs.

## Easy Mac setup

### Step 1: Get the project

```bash
git clone https://github.com/adamkushn8ir-cmyk/frontierforge.git
```

### Step 2: Open it in Visual Studio Code

Open Visual Studio Code.

Choose **File → Open Folder**, and select the `frontierforge` folder.

### Step 3: Open the Terminal

In Visual Studio Code, choose:

**Terminal → New Terminal**

A Terminal box will appear at the bottom of the screen.

### Step 4: Give the Mac helper files permission to run

Copy this command into the Terminal and press Return:

```bash
chmod +x scripts/*.sh
```

### Step 5: Build and check the program

Run:

```bash
./scripts/setup-mac.sh
```

This helper will:

1. Check that your Mac has an Apple chip.
2. Check that .NET is installed.
3. Download the required C# packages.
4. Build the program.
5. Test whether FrontierForge can use Apple MPS or the CPU.

When it works, you will see:

```text
Success! FrontierForge is ready.
```

## Run your first tiny AI

Run:

```bash
./scripts/run-mac-demo.sh
```

The helper performs four jobs:

1. Reads the sample text in `data/raw`.
2. Turns the text into training data.
3. Trains a very small model for 600 steps.
4. Asks the new model to continue the words `Once upon a time`.

The answer will be readable but muddled. That is normal: the demo has read seven very short stories, so it mostly remembers them and mixes them up.

## Use your own training text

Put text files inside this folder:

```text
data/raw
```

You can use files ending in:

- `.txt`
- `.md`
- `.jsonl`
- `.csv`

Only use text that you are allowed to use. Do not add private information or copyrighted collections unless you have permission.

After adding your files, run these commands from the main `FrontierForge` folder.

### 1. Prepare the text

```bash
dotnet run --project src/FrontierForge -- prepare \
  --config configs/mac-demo.json \
  --input data/raw
```

### 2. Train the model

```bash
dotnet run --project src/FrontierForge -- train \
  --config configs/mac-demo.json
```

### 3. Ask the model to write

```bash
dotnet run --project src/FrontierForge -- generate \
  --config configs/mac-demo.json \
  --checkpoint checkpoints/frontierforge-mac-demo-step-0000000600.dat \
  --prompt "Once upon a time" \
  --tokens 80
```

A checkpoint is a saved copy of the model's learned numbers. FrontierForge saves checkpoints inside the `checkpoints` folder.

## Useful commands

### Check your setup

```bash
dotnet run --project src/FrontierForge -- doctor
```

This tells you which system and computing device FrontierForge found.

### See how big a model is

```bash
dotnet run --project src/FrontierForge -- estimate \
  --config configs/mac-demo.json
```

### Force the CPU

FrontierForge normally chooses the best available device. If Apple MPS gives an error, try the CPU:

```bash
dotnet run --project src/FrontierForge -- train \
  --config configs/mac-demo.json \
  --device cpu
```

### Start the local web server

After training, run:

```bash
dotnet run --project src/FrontierForge -- serve \
  --config configs/mac-demo.json \
  --checkpoint checkpoints/frontierforge-mac-demo-step-0000000600.dat \
  --url http://localhost:5050/
```

Check that it is alive by opening this address in a browser:

```text
http://localhost:5050/health
```

The server is only a basic local example. Do not put it on the public internet until you add passwords, usage limits, safety checks, and other security protections.

## Make the model a little better

Open `configs/mac-demo.json` in Visual Studio Code.

The easiest number to change is:

```json
"steps": 600
```

A larger number lets the model practise for longer. With this little text, more steps make it recite the stories word for word. With more text, they make it better.

More training text helps far more than more steps.

The model can still produce nonsense, repeat itself, or learn mistakes from the text. Training longer does not guarantee that it becomes smart or truthful.

## The model-size files

The `configs` folder contains these examples:

| File | What it is for |
|---|---|
| `mac-demo.json` | The easiest first test on a Mac |
| `tiny.json` | A larger learning project |
| `124m.json` | A much larger experiment |
| `7b.json` | A cluster-sized design |
| `70b.json` | A very large cluster design |
| `405b.json` | A frontier-scale design |

Do not try to train `7b.json`, `70b.json`, or `405b.json` on a normal Mac. The computer will run out of memory.

You can safely use the `estimate` command with those files because it only calculates their approximate size.

Example:

```bash
dotnet run --project src/FrontierForge -- estimate \
  --config configs/405b.json
```

## Common problems

### `dotnet: command not found`

The .NET SDK is missing, or Terminal has not noticed it yet.

Install the .NET 10 SDK for macOS Arm64. Then close and reopen Visual Studio Code.

### The program says my Mac is Intel

The current version of TorchSharp used by this project supports Apple Silicon Macs, not Intel Macs.

### The Mac runs out of memory

Use `configs/mac-demo.json`. You can also lower these numbers in the config file:

- `contextLength`
- `layers`
- `embeddingSize`
- `microBatchSize`

### MPS gives an error

Run the same command again with:

```text
--device cpu
```

### The generated text is bad

That does not mean the program is broken. A model trained from nothing needs a great deal of good training text and computing time. The tiny demo is mainly there to prove that all the parts work.

### I cannot find my checkpoint

Look inside the `checkpoints` folder. Use the newest `.dat` file whose name matches your model.

## How the folders work

```text
FrontierForge/
├── configs/       Model and training settings
├── data/raw/      Text you want the model to read
├── data/shards/   Prepared training data
├── checkpoints/   Saved models
├── scripts/       Easy helper commands
├── src/           The C# program
├── tests/         Automated tests
└── docs/          Advanced notes
```

## Tests

```bash
dotnet test
```

The 14 tests check the parts that are easy to get quietly wrong: that the model cannot see the words it is being asked to predict, that the size estimate matches the real model, that no text is lost while preparing it, and that a trained model still knows its text after being saved and loaded.

## For advanced users

The main project uses the cross-platform CPU version of TorchSharp. On Apple Silicon, TorchSharp can also use Apple's MPS device when it is available.

For an NVIDIA computer cluster, the project file also supports these build choices:

```bash
dotnet build -p:TorchBackend=cuda-linux
```

or on Windows:

```powershell
dotnet build -p:TorchBackend=cuda-windows
```

The included shared-folder distributed trainer is only a slow correctness test. Real large-model training still needs NCCL, model sharding, high-speed networking, distributed checkpoints, large legal datasets, and many GPUs.

Read [`docs/FRONTIER-SCALE.md`](docs/FRONTIER-SCALE.md) when you are ready for the advanced cluster design.

## Safety and responsibility

You are responsible for how you train and use the model.

Use data legally. Protect private information. Test outputs carefully. A language model can make things up, copy bad patterns, produce harmful text, or give unsafe advice.
