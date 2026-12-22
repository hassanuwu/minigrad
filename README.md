# minigrad

A tiny neural network library in plain Python, made to understand how training really works.
Inspired by [karpathy/micrograd](https://github.com/karpathy/micrograd).

![The trained network separating two groups of dots](result.png)

The background color is the network's guess for every spot. It starts with 75 of 100 dots correct and ends with all 100.
These are the same dots it trained on. On 200 fresh dots it never saw, it gets 199 right.

**[Try the playground in your browser](https://hassanuwu.github.io/minigrad/)**

## Playground
![The playground after training](playground.jpg)

Draw your own dots, train the network live, and click any neuron to see its weights and gradients.
It runs on a JavaScript twin of the Python engine, and a test checks that both give the same gradients.
To run it on your own computer:

```
python -m http.server --directory docs
```

Then open http://localhost:8000.

## Recognizing paintings
![Training curves and confusion matrix](paintings_result.png)

The same engine learns to tell 8 famous paintings apart. A pretrained model (CLIP) turns each picture into numbers,
and a small `MLP([16, 12, 8])` built from `Value` does the learning, with softmax and cross-entropy.
It is tested on 64 cropped, tilted, blurred copies it never trained on: about 94% right on average over 5 random starts (89% to 97%).

```
py -3.14 download_paintings.py     # needs internet
py -3.14 extract_features.py       # needs torch, transformers, pillow, numpy
py train_paintings.py              # plain Python: uses only engine.py and nn.py
py -3.14 predict_painting.py photo.jpg
```

`paintings_features.json` is in the repo, so `train_paintings.py` works without the first two steps.

## How it works
1. **Forward:** every `Value` remembers which numbers it was made from, and how much it moves when each of them moves.
2. **Backward:** `backward()` walks from the error back to the start and multiplies those slopes (the chain rule).
3. **Update:** every weight takes a small step in the direction that lowers the error. Repeat.

```python
from engine import Value

a, b, c = Value(2), Value(-3), Value(10)
d = a * b + c
d.backward()
print(d.data, a.grad, b.grad, c.grad)  # 4 -3.0 2.0 1.0
```

## Files
| File | What it does |
|---|---|
| `engine.py` | `Value`: the math and the gradients |
| `nn.py` | `Neuron`, `Layer` and `MLP`, built from `Value` |
| `train.py` | Makes the dots, trains the network, saves the picture |
| `docs/` | The playground: plain HTML, CSS and JavaScript |
| `download_paintings.py`, `extract_features.py`, `train_paintings.py`, `predict_painting.py` | The painting recognizer |
| `test_engine.py`, `test_nn.py` | Check the gradients by nudging the inputs, and that the network learns |
| `test_twin.py` | Checks that the JavaScript engine matches the Python one (needs Node) |

## Run it
```
pip install matplotlib
python -m unittest
python train.py
```
