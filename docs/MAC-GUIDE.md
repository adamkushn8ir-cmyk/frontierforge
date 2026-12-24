[← Back](../README.md)

# Step-by-step guide

Everything from installing .NET to training on your own text. Written for a Mac, for someone who has never done this before.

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

The helper performs three jobs:

1. Turns the sample text in `data/raw` into training data.
2. Trains a very small model for 600 steps.
3. Asks the new model to continue the words `Once upon a time`.

The answer will be readable but muddled. That is normal: the demo has read seven very short stories, so it mostly remembers them and mixes them up.

## Try a model that is already trained

The repository includes a model trained on Shakespeare's plays, so you can try one without training anything.

```bash
dotnet run --project src/FrontierForge -- serve --model models/shakespeare
```

Then open this address in a browser, type the start of a line, and press **Continue**:

```text
http://localhost:5050
```

Press Control and C in the Terminal to stop it.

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
  --model checkpoints/frontierforge-mac-demo \
  --prompt "Once upon a time" \
  --tokens 80
```

A checkpoint is a saved copy of the model's learned numbers. FrontierForge saves them in the `checkpoints` folder, in a folder named after the model, and uses the best one.

### 4. See how training went

```bash
dotnet run --project src/FrontierForge -- report \
  --run checkpoints/frontierforge-mac-demo
```

This writes `report.html` into that folder. Open it in a browser to see the model's error falling, and what it wrote at each stage.

### If training is interrupted

Carry on from where it stopped:

```bash
dotnet run --project src/FrontierForge -- train \
  --config configs/mac-demo.json \
  --resume checkpoints/frontierforge-mac-demo
```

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
  --model checkpoints/frontierforge-mac-demo
```

Then open this address in a browser:

```text
http://localhost:5050
```

Keep the server on your own computer. If it has to be reachable by anything else, start it with `--api-key` and a long random key.

### Score the model on some text

```bash
dotnet run --project src/FrontierForge -- evaluate \
  --model checkpoints/frontierforge-mac-demo \
  --input data/raw
```

Lower is better. Text the model has seen scores much better than text it has not.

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
| `shakespeare.json` | A model that writes like the plays, in about half an hour |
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

### I cannot find my model

Look inside the `checkpoints` folder for a folder named after your model, and pass that folder to `--model`.

### It says to run prepare first

Training reads prepared data, not your text files. Run the `prepare` command again with the same config, then train.
