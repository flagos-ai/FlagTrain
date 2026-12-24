# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare a forward candidate and an independent reference with the same output gradients."""

import torch

from flag_train.reference_candidate import select_candidate
from flag_train.testing import assert_close


def check_backward(name, candidate, reference, args, inputs, outputs=None, frozen=()):
    candidate = select_candidate(candidate, reference, name)
    leaves = tuple(args[i].requires_grad_() for i in inputs if args[i] is not None)

    detached = tuple(args[i].requires_grad_() for i in frozen if args[i] is not None)

    def run(fn):
        result = fn(*args)
        if outputs is None:
            return (result,)
        return tuple(result[i] for i in outputs)

    expected = run(reference)
    actual = run(candidate)
    rng = torch.Generator().manual_seed(4281)
    upstream = tuple(torch.randn(t.shape, generator=rng).to(t) for t in expected)
    ref_grads = torch.autograd.grad(expected, leaves, upstream)
    grads = torch.autograd.grad(actual, leaves + detached, upstream, allow_unused=True)
    assert all(g is None for g in grads[len(leaves) :])
    for grad, ref in zip(grads, ref_grads):
        assert grad is not None
        assert_close(grad, ref, ref.dtype)
