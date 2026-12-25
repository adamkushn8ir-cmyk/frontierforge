[← Back](../README.md)

# How it works

A language model does one thing: given some text, guess what comes next. Everything else is doing that well, then doing it again.

The numbers below are for the Shakespeare model in [`configs/shakespeare.json`](../configs/shakespeare.json).

## 1. Text becomes tokens

[`BpeTokenizer.cs`](../src/FrontierForge/Tokenization/BpeTokenizer.cs) · [`BpeTrainer.cs`](../src/FrontierForge/Tokenization/BpeTrainer.cs)

A model reads numbers, not letters. The simplest way to turn text into numbers is one per byte, and [`Utf8ByteTokenizer.cs`](../src/FrontierForge/Tokenization/Utf8ByteTokenizer.cs) does exactly that. It works for every language with nothing to set up, but the model then has to spell every word out letter by letter.

Byte-pair encoding is the fix. Start from bytes, find the pair that sits side by side most often, and glue it into a new token. Do that again and again:

```
t + h   → th
th + e  → the
␣ + the → ␣the
```

After 253 rounds the plays are cut into 512 different tokens, and a token covers about two letters on average. Common words are one token. A word it has never seen still works, as several pieces.

The tokenizer is learned from your own text, and only from the part the model trains on.

## 2. Each token becomes a list of numbers

[`Transformer.cs`](../src/FrontierForge/Model/Transformer.cs)

Each token is looked up in a table and swapped for 192 numbers. Nobody decides what they mean. They start random, and training moves them.

## 3. Attention lets tokens look back

Each position asks a question, offers a label, and carries a value. Where a question and a label match, the value gets passed along. That is how the model can tell that after `ROMEO:` comes a speech, not another name.

It can only look backwards:

```csharp
attended = F.scaled_dot_product_attention(query, key, value, is_casual: time > 1);
```

Without that, the model would see the answer it is meant to be guessing. Its error would fall beautifully and it would have learned nothing. One of the tests checks for exactly this.

### Where a token is

"Dog bites man" and "man bites dog" use the same words. The model has to know the order.

Older models added a second table of numbers, one row per position. This one uses rotary positions, as current open models do: each pair of numbers in a question or a label is turned through an angle that grows with position. How well two tokens match then depends on how far apart they are, which is what matters, and there is no table to learn.

## 4. The other two parts of a block

- **Normalising.** Before each step the numbers are scaled to a steady size, so that four blocks stacked up do not blow up or fade out. This uses RMS normalisation: divide by the typical size, and that is all.
- **Feed-forward.** After looking back, each position thinks on its own for a moment. Here that is a gated layer (SwiGLU): one half of it decides how much of the other half gets through.

Four of these blocks sit in a row. Then one last table turns 192 numbers back into a score for each of the 512 tokens.

## 5. Training

[`Trainer.cs`](../src/FrontierForge/Training/Trainer.cs)

1. Take 32 random stretches of the plays, 128 tokens each.
2. Guess the next token at every position.
3. Measure how wrong the guesses were.
4. Work out which way to nudge each of the 1,869,504 numbers to be slightly less wrong.
5. Nudge them, and go again.

A few details keep that from falling apart. The size of the nudge **warms up** over the first 100 steps, because big steps from a random start throw the model off. It then **falls away** along a cosine curve so the model can settle. The nudges are **clipped**, so one odd batch cannot undo the last hundred.

### Knowing when to stop

The last 5% of the text is held back. The model never trains on it, and every few hundred steps it is scored on it.

That score is the honest one. Error on the training text always falls, because the model can simply memorise. Error on text it has never seen falls only while it is learning something general, and starts to rise when it stops. The checkpoint with the best held-out score is the one that gets used.

`report` draws both lines, with what the model wrote at each stage underneath.

### Stopping and carrying on

A checkpoint holds the weights and the optimiser's running averages, and which text is served at each step depends only on the step number. So a run that is stopped and resumed ends with exactly the weights it would have had anyway. A test trains one model straight through and another in two halves, and compares every number.

## 6. Writing

[`TextGenerator.cs`](../src/FrontierForge/Inference/TextGenerator.cs) · [`Sampler.cs`](../src/FrontierForge/Inference/Sampler.cs)

Give it a start, get a score for every possible next token, pick one, add it to the end, repeat.

- **Temperature** sets how adventurous the pick is. Low is safe and repetitive. High is lively and less accurate. Zero always takes the favourite.
- **Top-k** ignores everything outside the best 50 choices.
- **Top-p** keeps only the likeliest choices that together make up a set share of the probability.

### Not doing the same work twice

Writing token 100 the obvious way means running all 100 tokens through the model, then all 101 for the next one. But the first 100 have not changed.

So each layer keeps what it worked out about the tokens so far, and a new token costs one position of work. `bench` measures the difference. A test checks the cached scores match the uncached ones.

### Seeing inside

The model never writes a token. It gives every possible next token a probability, and something else picks one. That is usually thrown away. Here it can be kept:

- **How sure it was.** The probability it gave the token that was picked. These are the model's own numbers, before temperature or top-k touched them, so they say what the model believed and not what the settings did with it.
- **What it nearly wrote.** The few tokens it thought likeliest. Pick a different one, carry on from there, and the text goes another way.
- **Where it was looking.** Attention (section 3) is a set of shares: how much of each earlier token went into working out the next one. Each layer notes the shares for the newest position, and they are averaged over the layers and heads.

The last of these needs care in reading. It shows which earlier tokens fed into the choice, not why the choice was made. A token can be looked at hard and change nothing.

Watching costs a little speed and changes nothing about what is written. A test writes the same text with and without it, and another checks that the shares always add up to one and never point forwards.

## 7. Serving

[`OpenAiServer.cs`](../src/FrontierForge/Serving/OpenAiServer.cs)

`serve` puts the model behind the same web interface OpenAI's API uses, so anything written for that can talk to this by changing one address. It streams, so text appears as it is written. It also serves a page for trying the model in a browser.

Ask for `logprobs` the way OpenAI's API takes them and the probabilities above come back in the shape its tools expect. The page asks for more than that interface has room for, with `"inside": true`.

This is a model that continues text. It was not trained on conversations, so the chat endpoint lays the messages out as plain text and carries on from the end.

## 8. More than one process

[`GradientReducer.cs`](../src/FrontierForge/Training/GradientReducer.cs)

Several copies of the model each read different text, then average what they learned before every step, so they stay identical. Here they share it through files. Real clusters do the same thing over very fast links between graphics cards.

At the end each process writes a fingerprint of its weights, and refuses to finish if another's differs.

## Why the output looks the way it does

It has the shape of a play: a name in capitals, a colon, lines of about the right length, thee and thou. It does not make sense, because the model is tiny and has read one megabyte in its life.

More training would not fix that. It would memorise the plays. More text, and a bigger model to hold it, is what helps.
