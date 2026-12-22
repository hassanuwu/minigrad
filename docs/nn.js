// The JavaScript twin of nn.py.

import { Value } from "./engine.js";

class Neuron {
  constructor(inputCount, linear = false) {
    this.weights = Array.from({ length: inputCount }, () => new Value(Math.random() * 2 - 1));
    this.bias = new Value(0);
    this.linear = linear;
  }

  output(inputs) {
    const total = this.weights.reduce((total, weight, i) => total.add(weight.mul(inputs[i])), this.bias);
    return this.linear ? total : total.tanh();
  }
}

export class MLP {
  // Set lastLinear when the outputs are raw class scores (for softmax).
  constructor(sizes, lastLinear = false) {
    const last = sizes.length - 2;
    this.layers = sizes
      .slice(1)
      .map((neuronCount, i) =>
        Array.from({ length: neuronCount }, () => new Neuron(sizes[i], lastLinear && i === last)),
      );
  }

  // The outputs of every layer, so the page can show what each neuron sees. The last one is the guess.
  outputs(numbers) {
    let inputs = numbers.map((n) => new Value(n));
    return this.layers.map((layer) => (inputs = layer.map((neuron) => neuron.output(inputs))));
  }

  parameters() {
    return this.layers.flat().flatMap((neuron) => [...neuron.weights, neuron.bias]);
  }
}

// Fill in the gradients and return the error and how many dots are on the right side.
export function measure(network, dots) {
  for (const p of network.parameters()) p.grad = 0;
  if (dots.length === 0) return { error: 0, correct: 0 };

  let correct = 0;
  let total = new Value(0);
  for (const { x, y, group } of dots) {
    const [guess] = network.outputs([x, y]).at(-1);
    if (guess.data > 0 === group > 0) correct += 1;
    const miss = guess.add(new Value(-group));
    total = total.add(miss.mul(miss));
  }
  const error = total.mul(new Value(1 / dots.length));
  error.backward();
  return { error: error.data, correct };
}

// Move every number a little against its gradient.
export function update(network, learningRate) {
  for (const p of network.parameters()) p.data -= learningRate * p.grad;
}
