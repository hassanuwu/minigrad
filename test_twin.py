"""The JavaScript engine in docs/ must give the same error and gradients as the Python one. Needs Node."""

import json
import random
import subprocess
import unittest
from pathlib import Path

from nn import MLP

SIZES = [2, 8, 8, 1]
SCRIPT = """
import { MLP, measure } from "./docs/nn.js";
import { readFileSync } from "node:fs";
const { sizes, numbers, dots } = JSON.parse(readFileSync(0, "utf8"));
const network = new MLP(sizes);
network.parameters().forEach((p, i) => (p.data = numbers[i]));
const { error } = measure(network, dots);
console.log(JSON.stringify({ error, grads: network.parameters().map((p) => p.grad) }));
"""
SCRIPT_EXP_LOG = """
import { MLP } from "./docs/nn.js";
import { Value } from "./docs/engine.js";
import { readFileSync } from "node:fs";
const { numbers, point } = JSON.parse(readFileSync(0, "utf8"));
const network = new MLP([2, 3, 2], true);
network.parameters().forEach((p, i) => (p.data = numbers[i]));
const outs = network.outputs(point).at(-1);
const error = outs.reduce((total, out) => total.add(out.exp().add(new Value(1)).log()), new Value(0));
error.backward();
console.log(JSON.stringify({ error: error.data, grads: network.parameters().map((p) => p.grad) }));
"""


class TestTwin(unittest.TestCase):
    def test_same_error_and_gradients(self):
        random.seed(0)
        network = MLP(SIZES)
        dots = [{"x": random.uniform(-1, 1), "y": random.uniform(-1, 1), "group": g} for g in (1, -1) * 5]
        error = sum((network([d["x"], d["y"]])[0] - d["group"]) ** 2 for d in dots) / len(dots)
        error.backward()

        question = {"sizes": SIZES, "numbers": [p.data for p in network.parameters()], "dots": dots}
        answer = subprocess.run(
            ["node", "--input-type=module", "-e", SCRIPT],
            input=json.dumps(question), capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
        )
        twin = json.loads(answer.stdout)

        self.assertAlmostEqual(twin["error"], error.data)
        for p, grad in zip(network.parameters(), twin["grads"], strict=True):
            self.assertAlmostEqual(p.grad, grad)

    def test_exp_log_and_linear_last_layer(self):
        random.seed(0)
        network = MLP([2, 3, 2], last_linear=True)
        point = [0.3, -0.8]
        error = sum((out.exp() + 1).log() for out in network(point))  # uses exp, log and raw scores
        error.backward()

        question = {"numbers": [p.data for p in network.parameters()], "point": point}
        answer = subprocess.run(
            ["node", "--input-type=module", "-e", SCRIPT_EXP_LOG],
            input=json.dumps(question), capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
        )
        twin = json.loads(answer.stdout)

        self.assertAlmostEqual(twin["error"], error.data)
        for p, grad in zip(network.parameters(), twin["grads"], strict=True):
            self.assertAlmostEqual(p.grad, grad)


if __name__ == "__main__":
    unittest.main()
