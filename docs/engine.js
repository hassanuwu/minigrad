// The JavaScript twin of engine.py. JavaScript cannot redefine + and *, so they are .add() and .mul().

export class Value {
  constructor(data, parents = [], slopes = []) {
    this.data = data;
    this.grad = 0; // how much the final result moves when this number moves
    this.parents = parents; // the Values this one was made from
    this.slopes = slopes; // for each parent: how much this number moves when that parent moves
  }

  add(other) {
    return new Value(this.data + other.data, [this, other], [1, 1]);
  }

  mul(other) {
    return new Value(this.data * other.data, [this, other], [other.data, this.data]);
  }

  tanh() {
    const t = Math.tanh(this.data);
    return new Value(t, [this], [1 - t ** 2]);
  }

  exp() {
    const e = Math.exp(this.data);
    return new Value(e, [this], [e]);
  }

  log() {
    return new Value(Math.log(this.data), [this], [1 / this.data]);
  }

  backward() {
    const order = [];
    const seen = new Set();
    const stack = [[this, false]];

    while (stack.length > 0) {
      const [value, expanded] = stack.pop();
      if (expanded) {
        order.push(value); // added only after all its parents
      } else if (!seen.has(value)) {
        seen.add(value);
        stack.push([value, true]);
        for (const parent of value.parents) {
          if (!seen.has(parent)) stack.push([parent, false]);
        }
      }
    }

    this.grad = 1; // moving the result by 1 moves the result by 1
    for (const value of order.reverse()) {
      value.parents.forEach((parent, i) => {
        parent.grad += value.slopes[i] * value.grad;
      });
    }
  }
}
