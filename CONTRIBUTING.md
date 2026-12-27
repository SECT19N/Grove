# Contributing

Thank you for helping with Grove. Bug reports, documentation, tests and code are all welcome. Everyone who takes part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs:** open an issue with the smallest program that shows the problem.
- **Small fixes:** send a pull request directly.
- **New features or larger changes:** open an issue first, so no work is wasted. [TODO.md](TODO.md) lists ideas that are agreed on or worth discussing.
- **Security problems:** do not open a normal issue. See the [security policy](SECURITY.md).

## Building and testing

You need the .NET 11 SDK.

```
dotnet build Grove.slnx
dotnet test Grove.slnx
```

Tests of the graphics chip are skipped on computers without an OpenCL driver. For changes that affect speed, compare before and after:

```
dotnet run -c Release --project Grove.Benchmarks
```

## Guidelines

- **No third-party packages in the library.** Only the test projects use some, for xUnit.
- Follow `.editorconfig`: braces on the same line and around every body, and written-out types instead of `var`.
- Document public types and members with XML comments.
- Say in the `<remarks>` of a new public type when to use it and when not. Put its example into `Grove.Examples.Tests`, where it is tested, and link it with `<example><code source="..." region="..." /></example>`.
- Add tests for new behaviour, and a test that fails without the fix for bugs.
- Update the guides in `docs/guides` when something changes for users. To see the site, run `dotnet tool restore` once and then `dotnet docfx docs/docfx.json --serve`.
- Do not commit datasets, model weights or build output.

## Pull requests

- Branch from `master` and keep each pull request to one topic.
- Say what changed, why, and how you tested it.
- Name the source and licence of any code you copied or ported, and keep its notices. The licence must be compatible with Apache 2.0.
- You may use AI tools, but you are responsible for what you send: read it, understand it and test it.

Unless you state otherwise, contributions you submit are under the [Apache License 2.0](LICENSE.txt), as its section 5 describes.
