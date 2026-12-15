import random
import unittest

from nn import MLP


class TestNetwork(unittest.TestCase):
    def test_parameter_count(self):
        # (2 weights + 1 bias) * 3 neurons, then (3 weights + 1 bias) * 1 neuron
        self.assertEqual(len(MLP([2, 3, 1]).parameters()), 13)

    def test_wrong_number_of_inputs_fails(self):
        with self.assertRaises(ValueError):
            MLP([2, 1])([1.0])

    def test_one_step_against_the_gradient_lowers_the_error(self):
        random.seed(0)
        network = MLP([2, 3, 1])

        def error():
            return (network([0.5, -1.0])[0] - 1) ** 2

        before = error()
        before.backward()
        for p in network.parameters():
            p.data -= 0.01 * p.grad
        self.assertLess(error().data, before.data)


if __name__ == "__main__":
    unittest.main()
