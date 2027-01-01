# Searching

`Grove.Search` keeps entries in an index and finds the ones that fit a question. It works by meaning, by words, or both together.

| You have | Use |
|---|---|
| Questions in other words than the texts | `VectorIndex` with the vectors of a `TextEncoder` |
| Names, part numbers and other exact words | `WordIndex`, which needs no model |
| Both | Both, joined with `SearchHits.Combine` |
| Weights for words from another program | `SparseIndex` |

## By meaning

```csharp
TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
string[] texts = ["He broke his leg while skiing.", "Tomatoes need a lot of sun."];
VectorIndex index = new(size: 384);
index.Add(texts, encoder.Embed(texts));
index.Save("notes.index");

VectorIndex loaded = VectorIndex.Load("notes.index");                     // next time, nothing has to be calculated again
foreach (SearchHit result in loaded.Search(encoder.Embed(["I hurt myself during a holiday"]), count: 10)) {
    Console.WriteLine($"{result.Score:F2} {result.Text}");
}
```

- The text of an entry can be anything that helps you to find it again, such as the name of a file. So the index also works with the vectors of pictures.
- `Add` returns the id of each entry. It stays the same when others are removed with `Remove`.
- Vectors are compared by their direction. With `byDirection: false`, their length counts too.
- A damaged file, or vectors of another size, give an error that says what is wrong.
- Use the same model for the texts and the questions. Vectors of two models cannot be compared, also if they have the same size.

### Very many entries

Usually, a search compares the question with every vector. This never misses anything. Two settings help with very many entries:

```csharp
VectorIndex small = new(size: 64, NumberType.Int8);                       // a quarter of the memory
VectorIndex fast = new(size: 64, graph: new GraphOptions());              // looks only at some of the vectors
small.Add(names, vectors);
fast.Add(names, vectors);

SearchHit nearest = fast.Search(question, count: 1)[0];
SearchHit certain = fast.Search(question, count: 1, isExact: true)[0]; // compares with all of them
```

With a graph (HNSW), each vector knows some near ones, and the search walks from one to the next. Measured on a laptop (Core i5-1135G7, 4 cores) with vectors of 384 numbers, one question at a time. Missed is how many of the 10 best finds are not found:

| Vectors | Search | Time per question | Memory | Adding all | Missed |
|---|---|---|---|---|---|
| 10,000 real | every vector | 1.1 ms | | 0.1 s | none |
| 10,000 real | every vector, `Int8` | 0.7 ms | | 0.1 s | 0.4 % |
| 10,000 real | graph | 0.2 ms | | 1.5 s | 0.1 % |
| 99,800 real | every vector | 3.2 ms | 220 MB | 0.3 s | none |
| 99,800 real | every vector, `Int8` | 1.2 ms | 105 MB | 0.4 s | 0.7 % |
| 99,800 real | graph | 0.3 ms | 250 MB | 14 s | 1.0 % |
| 100,000 random | graph | 0.8 ms | 256 MB | 37 s | 87.9 % |
| 1,000,000 random | every vector | 28 ms | 1,640 MB | 2.3 s | none |
| 1,000,000 random | every vector, `Int8` | 11 ms | 491 MB | 3.6 s | not measured |
| 1,000,000 mixed | graph, `Int8` | 0.5 ms | 759 MB | 207 s | 5.3 % |

- "Real" are the vectors that all-MiniLM-L6-v2 gives to the descriptions of .NET functions. "Random" are made-up numbers.
- "Mixed" are weighted sums of two real vectors each, because there were only 100,000 real ones. The questions were real texts that are not in the index.
- The misses of `Int8` with a graph are counted against `Int8` without one.
- A graph needs vectors with near neighbours. Random ones have none, so it misses most of them. Real ones do.
- So start without a graph. Without one, adding takes almost no time.
- Larger numbers in `GraphOptions` miss less and take longer. To see how much your own vectors miss, compare with `isExact: true`.

## By words

```csharp
WordIndex index = new();
index.Add(["Pump AB-1234 for cold water", "Pump CD-77 for hot water", "Seal for AB-1234"]);
IReadOnlyList<SearchHit> found = index.Search("hot water pump");       // "Pump CD-77 for hot water" comes first
IReadOnlyList<SearchHit> parts = index.Search("ab1234");               // both texts with this number

index.Remove(parts[0].Id);
index.Save(path);
```

- Rare words count more than common ones, and long texts do not win just because they are long (BM25).
- A number such as `AB-1234` is kept whole, and its parts are found too.
- It does not know that "car" and "cars" belong together. Give it your own function for the words if you need that, and use the same one when loading.

## Both together

The scores of two kinds of search cannot be compared, but their places can. `Combine` puts first what is near the top of several lists:

```csharp
VectorIndex meaning = new(size: 2);
WordIndex words = new();
meaning.Add(texts, vectors);
words.Add(texts);                                                         // the same texts in the same order, so that the ids are the same

IReadOnlyList<SearchHit> best = SearchHits.Combine(10, meaning.Search(question, 50), words.Search("ab-1234", 50));
```

## Weights for words

`SparseIndex` takes vectors in which almost everything is 0, and compares only the places that the question has:

```csharp
SparseIndex index = new();
index.Add(["winter", "summer"], [new SparseVector([17, 250], [1.5f, 0.3f]), new SparseVector([250, 999], [0.2f, 2f])]);

SearchHit best = index.Search(new SparseVector([17, 999], [1f, 0.1f]))[0];  // 1 * 1.5 is more than 0.1 * 2
```

## Is it good?

Write down some questions and what should be found for each. Then you can compare models and settings:

```csharp
int[][] found = [[4, 7, 1], [2, 9, 5]];                                   // ids for two questions, best first
int[][] right = [[7], [2, 3]];                                            // what should have been found

double share = SearchMetrics.Recall(found, right, count: 3);              // 0.75: all of the first, and half of the second
double place = SearchMetrics.ReciprocalRank(found, right);                // 0.75: second place (1/2) and first place (1)
```

The sample `similar` keeps its index in a file and calculates only new lines:

```
dotnet run -c Release --project Grove.Samples -- similar "pump for hot water" parts.txt words
```
