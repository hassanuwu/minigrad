class Value:
    """A number that remembers which numbers it was made from."""

    def __init__(self, data, parents=(), slopes=()):
        self.data = data
        self.grad = 0.0  # how much the final result moves when this number moves
        self.parents = parents  # the Values this one was made from
        self.slopes = slopes  # for each parent: how much this number moves when that parent moves

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
