import torch

from wbt_training.supermimic.learner import ImaginedLearner


def test_terminal_chunking_preserves_every_sample_reference_and_gradient():
    torch.manual_seed(9)
    inputs = [torch.randn(517,3,requires_grad=True) for _ in range(8)]
    state,previous,default,ref,com,*bodies = inputs
    calls = []
    def observation(state,previous,default,reference,com,bodies):
        calls.append(len(state))
        return (state.sin()+previous.square()+default.square()+reference['target']*com+
                bodies[0]*bodies[1]+bodies[2].tanh())
    learner = object.__new__(ImaginedLearner)
    learner._terminal_observation = observation
    expected = observation(state,previous,default,{'target':ref},com,bodies)
    expected_grad = torch.autograd.grad(expected.square().sum(),inputs,retain_graph=True)
    calls.clear()
    actual = learner.terminal_critic_inputs(state,previous,default,{'target':ref},com,bodies)
    actual_grad = torch.autograd.grad(actual.square().sum(),inputs)
    assert calls == [256,256,5]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    for actual_value,expected_value in zip(actual_grad,expected_grad):
        torch.testing.assert_close(actual_value,expected_value,atol=0,rtol=0)
