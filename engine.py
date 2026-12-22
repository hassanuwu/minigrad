import math


class Value:
    """A number that remembers which numbers it was made from."""

    def __init__(self, data, parents=(), slopes=()):
        self.data = data
        self.grad = 0.0  # how much the final result moves when this number moves
        self.parents = parents  # the Values this one was made from
        self.slopes = slopes  # for each parent: how much this number moves when that parent moves

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = as_value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = as_value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, power):
        # power is a plain number, not a Value
        return Value(self.data**power, (self,), (power * self.data ** (power - 1),))

    def tanh(self):
        """Squash any number to between -1 and 1."""
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t**2,))

    def relu(self):
        """Keep positive numbers, turn negative ones into 0."""
        return Value(max(0, self.data), (self,), (1 if self.data > 0 else 0,))

    def exp(self):
        """e raised to this number (used to turn scores into probabilities)."""
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        """Natural log of a positive number (used to measure probability error)."""
        return Value(math.log(self.data), (self,), (1 / self.data,))

    # The rest is built from the operations above, so their slopes come for free
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return other + -self

    def __truediv__(self, other):
        return self * as_value(other) ** -1

    def __rtruediv__(self, other):
        return other * self**-1

    # Python calls these when the plain number is on the left: 2 + a, 2 * a
    __radd__ = __add__
    __rmul__ = __mul__

    def backward(self):
        """Fill in .grad for every number that this one was made from."""
        order = []
        seen = set()
        stack = [(self, False)]

        while stack:
            value, expanded = stack.pop()
            if expanded:
                order.append(value)  # added only after all its parents
            elif value not in seen:
                seen.add(value)
                stack.append((value, True))
                for parent in value.parents:
                    if parent not in seen:
                        stack.append((parent, False))

        self.grad = 1.0  # moving the result by 1 moves the result by 1
        for value in reversed(order):
            for parent, slope in zip(value.parents, value.slopes):
                # += because one number can be used in several places
                parent.grad += slope * value.grad


def as_value(x):
    return x if isinstance(x, Value) else Value(x)
