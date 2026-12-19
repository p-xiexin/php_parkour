"""Local extensions to LoNG's optimizer step."""

import torch

from thirdparty.supermimic.algorithm import _optimize


def test_split_optimizers_share_one_gradient_norm_and_ignore_diagnostics():
    x = torch.nn.Parameter(torch.tensor(1.))
    y = torch.nn.Parameter(torch.tensor(2.))
    optimizers = [torch.optim.SGD([x], lr=1.), torch.optim.SGD([y], lr=.5)]
    objective = 3 * x + 4 * y, {"Loss/Diagnostic": x + y}
    total, norm, terms = _optimize(optimizers, objective, max_grad_norm=1.)

    torch.testing.assert_close(norm, torch.tensor(5.))
    torch.testing.assert_close(torch.stack((x, y)), torch.tensor([.4, 1.6]))
    torch.testing.assert_close(total, torch.tensor(11.))
    torch.testing.assert_close(terms["Loss/Diagnostic"], torch.tensor(3.))
    assert not total.requires_grad and not terms["Loss/Diagnostic"].requires_grad
