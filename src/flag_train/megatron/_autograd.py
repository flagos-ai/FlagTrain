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

from functools import wraps
from inspect import signature

import torch


def with_backward(function, *grad_indices):
    """Keep the selected forward kernel, including backend overrides."""

    def decorate(kernel):
        sig = signature(kernel)

        @wraps(kernel)
        def run(*args, **kwargs):
            if not torch.is_grad_enabled():
                return kernel(*args, **kwargs)
            if kwargs or len(args) != len(sig.parameters):
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                args = bound.args
            if any(
                torch.is_tensor(args[i]) and args[i].requires_grad for i in grad_indices
            ):
                return function.apply(kernel, *args)
            return kernel(*args)

        return run

    return decorate
