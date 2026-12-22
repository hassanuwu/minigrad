# minigrad

A tiny neural network library in plain Python, built to understand how training really works.
Every number remembers how it was made, so the network can work out how to improve itself.

[![Live playground](https://img.shields.io/badge/playground-live-2459c4)](https://hassanuwu.github.io/minigrad/)
![Python](https://img.shields.io/badge/python-3.10%2B-2459c4)
![Dependencies](https://img.shields.io/badge/engine%20dependencies-none-d9661f)
![Tests](https://img.shields.io/badge/tests-12%20passing-d9661f)

[![The playground after training on two moons](playground.jpg)](https://hassanuwu.github.io/minigrad/)

**[Open the playground →](https://hassanuwu.github.io/minigrad/)** Draw two groups of dots, press Train, and click any neuron to see what it has learned.

## Highlights

- **About 100 lines of engine.** `Value` does the math and the gradients with nothing but the Python standard library.
- **Checked by nudging.** Every gradient is compared with the answer you get by moving the input a tiny bit.
- **Two languages, one engine.** The playground runs a JavaScript twin, and a test makes sure both give the same gradients.
- **Real results.** It separates two moons of dots and recognizes 8 famous paintings, tested on data it never saw.

## Results

| Task | Network | Training data | Data it never saw |
|---|---|---|---|
| Two moons of dots | `MLP([2, 8, 8, 1])` | 100 of 100 | **199 of 200** |
| 8 famous paintings | `MLP([16, 12, 8])` | 100% | **about 94%** (89 to 97% over 5 random starts) |

### Two moons

![The trained network separating two moons of dots](result.png)

The color is the network's guess for every spot: blue for one group, orange for the other.
It starts with 75 of 100 dots right, gets all 100 after 80 rounds, and 199 of 200 fresh dots right.

### Paintings

![Training error and the guesses for each unseen painting](paintings_result.png)

A pretrained model (CLIP) turns each picture into numbers, and a small network built from `Value` learns to name the painting, using softmax and cross-entropy.
It is tested on 64 cropped, tilted, blurred copies it never trained on. This run got 57 of 64 right; 4 of its 7 mistakes were guessed as American Gothic.

## Quick start

```
pip install matplotlib
py -m unittest       # 12 tests
py train.py          # trains on two moons, saves result.png
```

Run the playground on your own computer:

```
py -m http.server --directory docs
```

Then open http://localhost:8000. (On Mac or Linux, use `python3` instead of `py`.)

## How it works

```python
from engine import Value

a, b, c = Value(2), Value(-3), Value(10)
d = a * b + c
d.backward()
print(d.data, a.grad, b.grad, c.grad)  # 4 -3.0 2.0 1.0
```

1. **Forward:** every `Value` remembers which numbers it was made from, and how much it moves when each of them moves.
2. **Backward:** `backward()` walks from the result back to the start and multiplies those slopes (the chain rule). `a.grad` is -3: nudge `a` up by 1 and `d` goes down by 3.
3. **Update:** every weight takes a small step in the direction that lowers the error. Repeat.

## Recognize paintings yourself

```
py -3.14 download_paintings.py       # needs internet
py -3.14 extract_features.py         # needs torch, transformers, pillow, numpy
py train_paintings.py                # plain Python: only engine.py and nn.py
py -3.14 predict_painting.py photo.jpg
```

`paintings_features.json` is in the repo, so `train_paintings.py` works without the first two steps.
Add your own painting by making a folder under `paintings/` with a few photos, then run the steps again.

## Files

| File | What it does |
|---|---|
| `engine.py` | `Value`: the math and the gradients |
| `nn.py` | `Neuron`, `Layer` and `MLP`, built from `Value` |
| `train.py` | Makes two moons of dots, trains the network, saves the picture |
| `docs/` | The playground: plain HTML, CSS and JavaScript, no build step |
| `download_paintings.py` | Downloads the 8 paintings from Wikipedia |
| `extract_features.py` | Turns each picture into 16 numbers with CLIP |
| `train_paintings.py` | Trains the painting network and saves the chart |
| `predict_painting.py` | Names the painting in a photo, or says it doesn't know it |
| `test_engine.py`, `test_nn.py` | Check the gradients by nudging, and that the network learns |
| `test_twin.py` | Checks that the JavaScript engine matches the Python one (needs Node) |

## Credits

Inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).
The painting images are downloaded from Wikipedia when you run the script; they are not stored in this repo.

## License

[MIT](LICENSE)
