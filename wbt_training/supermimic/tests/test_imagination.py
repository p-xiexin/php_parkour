"""解析终止概率与连续想象轨迹。"""

from wbt_training.supermimic.env.reward import termination_probability

import torch

from wbt_training.supermimic.env.task import TensorTask


def test_analytic_termination_preserves_all_php_thresholds_and_compiles():
    task = object.__new__(TensorTask)
    task.termination_thresholds = (.5, .8, .4)
    thresholds = torch.tensor(task.termination_thresholds, dtype=torch.float64)
    normalized = torch.tensor([
        [0., 0., 0.], [1., .2, .3], [.2, 1., .3], [.2, .3, 1.],
        [1.05, .3, .4], [.2, 1.10, .3], [.2, .3, 1.15],
    ], dtype=torch.float64)
    errors = (normalized * thresholds).requires_grad_()
    expected = torch.sigmoid((normalized.amax(-1) - 1.) / .05)
    actual = termination_probability(task, errors)
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(actual[1:4], torch.full((3,), .5, dtype=torch.float64))
    gradient, = torch.autograd.grad(actual.sum(), errors)
    expected_gradient = torch.zeros_like(errors)
    # 唯一最大的归一化误差控制终止概率；三个 PHP 终止条件均保留梯度。
    for row in range(1, len(errors)):
        col = int(normalized[row].argmax())
        expected_gradient[row, col] = expected[row] * (1 - expected[row]) / (.05 * thresholds[col])
    torch.testing.assert_close(gradient[1:], expected_gradient[1:], rtol=1e-13, atol=1e-13)
    compiled = torch.compile(termination_probability, fullgraph=True, backend="aot_eager")
    compiled_value = compiled(task, errors)
    compiled_gradient, = torch.autograd.grad(compiled_value.sum(), errors)
    torch.testing.assert_close(compiled_value, actual, rtol=0, atol=0)
    torch.testing.assert_close(compiled_gradient, gradient, rtol=0, atol=0)
