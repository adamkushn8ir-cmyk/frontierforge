[← Back](../README.md)

# How it works

A language model does one thing: given some text, guess what comes next. Everything else is doing that well, then doing it again.

## 1. Text becomes numbers

[`Utf8ByteTokenizer.cs`](../src/FrontierForge/Tokenization/Utf8ByteTokenizer.cs)

Computers already store text as bytes, so the model reads bytes. There are 256 of them, plus three special markers, which makes a vocabulary of 259.

Large models use tens of thousands of word pieces instead. Bytes are slower to learn from, but there's nothing to train first, and every language and emoji works without extra effort.

## 2. Each number becomes a list of numbers

[`DecoderOnlyTransformer.cs`](../src/FrontierForge/Model/DecoderOnlyTransformer.cs)

Each byte is looked up in a table and swapped for 128 numbers. A second table adds 128 more for its position, because "dog bites man" and "man bites dog" use the same words.

Nobody decides what those numbers mean. They start random, and training moves them.

## 3. Attention lets letters look back

Each position asks a question, offers a label, and carries a value. Where a question and a label match, that value gets passed along. It's how the model can tell that the "e" after "th" is probably the end of "the".

The rule that matters is that it can only look backwards:

```csharp
var attended = F.scaled_dot_product_attention(query, key, value, is_casual: true);
```

Without that flag the model would see the answer it's meant to be guessing. Its error would fall beautifully and it would have learned nothing. One of the tests checks for exactly this.

## 4. Training

[`Trainer.cs`](../src/FrontierForge/Training/Trainer.cs)

1. Take 16 random stretches of text, 64 bytes each.
2. Guess the next byte at every position.
3. Measure how wrong the guesses were.
4. Work out which way to nudge each of the 435,840 numbers to be slightly less wrong.
5. Nudge them, and go again.

After 10 steps the error averages 5.16, which is close to guessing at random. After 600 it's 0.21.

Three details stop that from falling apart. The learning rate **warms up** over the first 50 steps, because big steps from a random start throw the model off. It then **falls away** along a cosine curve so the model can settle. And the gradients are **clipped**, so one odd batch can't undo the last hundred.

## 5. Writing

[`TextGenerator.cs`](../src/FrontierForge/Inference/TextGenerator.cs)

Give it a start, get a score for every possible next byte, pick one, add it to the end, repeat.

- **Temperature** sets how adventurous the pick is. Low is safe and repetitive. High is lively and less accurate.
- **Top-k** ignores everything outside the best 50 choices.

## 6. More than one process

[`GradientReducer.cs`](../src/FrontierForge/Training/GradientReducer.cs)

Several copies of the model each read different text, then average what they learned before every step, so they stay identical. Here they share it through files. Real clusters do the same thing over very fast links between graphics cards.

## Why the output looks the way it does

At step 50 it has learned which letters are common and that spaces exist. By 100 it has short words. By 200 it knows sentences start with a capital and end with a full stop. By 600 it has names, speech marks and whole phrases, many of them straight from the stories.

With so little text, more training wouldn't make it cleverer. It would just memorise the stories perfectly. More text is what helps.
