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

    # Python calls these when the plain number is on the left: 2 + a, 2 * a
    __radd__ = __add__
    __rmul__ = __mul__

    def backward(self):
        """Fill in .grad for every number that this one was made from."""
        order = []
        seen = set()

        # shortcut: recursion stops near 1000 chained operations, use a loop with a stack for bigger networks
        def visit(value):
            if value not in seen:
                seen.add(value)
                for parent in value.parents:
                    visit(parent)
                order.append(value)  # added only after all its parents

        visit(self)

        self.grad = 1.0  # moving the result by 1 moves the result by 1
        for value in reversed(order):
            for parent, slope in zip(value.parents, value.slopes):
                # += because one number can be used in several places
                parent.grad += slope * value.grad


def as_value(x):
    return x if isinstance(x, Value) else Value(x)
