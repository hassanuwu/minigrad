"""Check every gradient the slow way: nudge the input and see how far the result moves."""

import unittest

from engine import Value

NUDGE = 1e-6


class TestGradients(unittest.TestCase):
    def check(self, formula, *numbers):
        inputs = [Value(n) for n in numbers]
        formula(*inputs).backward()

        for i, value in enumerate(inputs):
            up, down = list(numbers), list(numbers)
            up[i] += NUDGE
            down[i] -= NUDGE
            rise = formula(*map(Value, up)).data - formula(*map(Value, down)).data
            self.assertAlmostEqual(value.grad, rise / (2 * NUDGE), places=4)

    def test_worked_example(self):
        a, b, c = Value(2), Value(-3), Value(10)
        d = a * b + c
        d.backward()
        self.assertEqual(d.data, 4)
        self.assertEqual((a.grad, b.grad, c.grad), (-3, 2, 1))

    def test_each_operation(self):
        self.check(lambda a, b: a + b, 2.0, -3.0)
        self.check(lambda a, b: a - b, 2.0, -3.0)
        self.check(lambda a, b: a * b, 2.0, -3.0)
        self.check(lambda a, b: a / b, 2.0, -3.0)
        self.check(lambda a: a**3, 2.0)
        self.check(lambda a: a.tanh(), 0.5)
        self.check(lambda a: a.relu(), 2.0)
        self.check(lambda a: a.relu(), -2.0)
        self.check(lambda a: a.exp(), 0.7)
        self.check(lambda a: a.log(), 2.3)

    def test_plain_number_on_the_left(self):
        self.check(lambda a: 5 + a, 2.0)
        self.check(lambda a: 5 - a, 2.0)
        self.check(lambda a: 5 * a, 2.0)
        self.check(lambda a: 5 / a, 2.0)

    def test_number_used_twice(self):
        self.check(lambda a: a * a + a, 3.0)

    def test_long_formula(self):
        self.check(lambda a, b, c: ((a * b + c).tanh() / (a**2 + 1) - b) * (c - a), 0.7, -1.2, 0.4)

    def test_deep_chain_no_recursion_error(self):
        x = Value(1.0)
        y = x
        for _ in range(2000):
            y = y + 0.5
        y.backward()
        self.assertEqual(y.data, 1001.0)
        self.assertEqual(x.grad, 1.0)


if __name__ == "__main__":
    unittest.main()
