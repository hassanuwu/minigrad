import random

from engine import Value


class Neuron:
    """Multiply each input by a weight, add them up with a bias, squash the total."""

    def __init__(self, input_count, linear=False):
        self.weights = [Value(random.uniform(-1, 1)) for _ in range(input_count)]
        self.bias = Value(0.0)
        self.linear = linear

    def __call__(self, inputs):
        total = self.bias
        for weight, x in zip(self.weights, inputs, strict=True):
            total = total + weight * x
        return total if self.linear else total.tanh()

    def parameters(self):
        return self.weights + [self.bias]


class Layer:
    """Several neurons that all look at the same inputs."""

    def __init__(self, input_count, neuron_count, linear=False):
        self.neurons = [Neuron(input_count, linear=linear) for _ in range(neuron_count)]

    def __call__(self, inputs):
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    """Layers in a row: the outputs of one are the inputs of the next.

    MLP([2, 8, 8, 1]) takes 2 inputs, has two layers of 8 neurons, and gives 1 output.
    Set last_linear=True when the outputs are raw class scores (for softmax).
    """

    def __init__(self, sizes, last_linear=False):
        last = len(sizes) - 2
        self.layers = [
            Layer(a, b, linear=(last_linear and i == last))
            for i, (a, b) in enumerate(zip(sizes, sizes[1:]))
        ]

    def __call__(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
