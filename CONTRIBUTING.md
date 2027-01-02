# Contributing

Thank you for helping with Grove. Bug reports, documentation, tests and code are all welcome. Everyone who takes part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs:** open an issue with the smallest program that shows the problem.
- **Small fixes:** send a pull request directly.
- **New features or larger changes:** open an issue first, so no work is wasted. The [open issues](https://github.com/SECT19N/Grove/issues) list ideas that are agreed on or worth discussing.
- **Security problems:** do not open a normal issue. See the [security policy](SECURITY.md).

## Building and testing

You need the .NET 10 SDK or a newer one.

```
dotnet build Grove.slnx
dotnet test Grove.slnx
```

Tests of the graphics chip are skipped on computers without an OpenCL driver. For changes that affect speed, compare before and after:

```
dotnet run -c Release --project Grove.Benchmarks -- "LoRA step"
```

The last part is optional and picks benchmarks by name. Laptops slow down when they get hot, so run both versions in turns and several times.

During training, `Grove.Core/Arrays.cs` uses the arrays of finished gradients again. If you change a gradient function or a kernel, also run the tests with the environment variable `GROVE_CHECK_ARRAYS` set to `1`. It fills returned arrays with "not a number", so an array that is read too late or not fully written shows up at once.

## Guidelines

- **No third-party packages in the library.** Only the test projects use some, for xUnit.
- Follow `.editorconfig`: braces on the same line and around every body, and written-out types instead of `var`.
- Document public types and members with XML comments.
- Say in the `<remarks>` of a new public type when to use it and when not. Put its example into `Grove.Examples.Tests`, where it is tested, and link it with `<example><code source="..." region="..." /></example>`.
- Add tests for new behaviour, and a test that fails without the fix for bugs.
- Update the guides in `docs/guides` when something changes for users. To see the site, run `dotnet tool restore` once and then `dotnet docfx docs/docfx.json --serve`.
- Do not commit datasets, model weights or build output.

## Own code, libraries and other languages

- The library itself is C# and needs nothing else to be installed.
- If a step is too slow, measure it in a real network and improve the C# first.
- If a well-known library is still at least twice as fast, it may become an **optional** project of its own, such as `Grove.Backends.OpenBlas`. Without it, everything must still work.
- Code for a graphics chip is written in the language of that chip, such as OpenCL C or CUDA, and lives in its `Grove.Backends` project.
- Our own C++ or Rust is the last choice, because it has to be built and tested for every system.

| If | Then |
|---|---|
| it is normal code, or maths on the processor | write it in C#, without a library |
| a step in C# is too slow | measure it in a real network, and improve the C# first |
| a good library is still at least twice as fast | offer it as an optional project. Everything must work without it |
| it runs on a graphics chip | use the language of the chip, in its `Grove.Backends` project |
| none of this is enough, and no library does the job | think about C++ or Rust, and open an issue first |

## Adding a model family

Most published transformers are the same parts in another combination. A family is a short description of which parts it uses:

1. Look at the `config.json` and the names of the weights of a small model, and at its published formulas.
2. Add a function to `Grove.Generate/EncoderFamilies.cs` or `DecoderFamilies.cs` and to the list at the top. It reads the settings and returns the options of the network and the rules for the names.
   The parts to choose from are in `TransformerOptions` and `LayerDetails`: learned, rotary or no positions, distances between tokens (as biases or as vectors), the kind and place of the norms, gates, biases, the activation, the size of the heads and of the token vectors, windows, and shared layers. A new language model needs no second description to make vectors.
   For ready-made classifiers of the family, name their last layers in `EncoderFamilies.Heads`.
3. Refuse settings that Grove cannot calculate, with `Refuse` or `Expect` of `ModelSettings`. An error is better than wrong answers.
   Recipes for long texts (`rope_scaling`) are shared by all families. A new one is a record that extends `RotaryScaling`, and a line in `Grove.Generate/RotaryRecipes.cs` that reads its settings.
4. If a part is missing, add it to `Grove.Nn` as an option whose default changes nothing, so that saved models still load.
   If llama.cpp can store a language model of the family, describe in `Grove.Generate/GgufFamilies.cs` what its files leave out or change. The rest is shared.
5. Add a tiny made-up model to `EncoderFamilyTests` or `DecoderFamilyTests`, and compare it with the formulas in `Formulas.cs`. They are written with plain loops, so that both do not share a mistake.
6. If you can, compare a real model with another program. Add the family to the table in `docs/guides/language.md`, and say there what was checked.

## Pull requests

- Branch from `master` and keep each pull request to one topic.
- Say what changed, why, and how you tested it.
- Name the source and licence of any code you copied or ported, and keep its notices. The licence must be compatible with Apache 2.0.
- You may use AI tools, but you are responsible for what you send: read it, understand it and test it.

Unless you state otherwise, contributions you submit are under the [Apache License 2.0](LICENSE.txt), as its section 5 describes.

## Comments

- Read the whole issue or pull request first, and check that what you suggest does not exist already.
- Add something new: a measurement, an example, a question, or a reason for or against. For plain agreement, use a reaction.
- The rule for AI tools counts here too: do not post output you have not read and checked.
- Spam, advertising and comments that ignore the issue may be hidden or deleted without a reply. Whoever keeps posting them may be blocked.
