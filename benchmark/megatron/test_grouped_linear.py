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


"""Time grouped_linear using the same workload and reference as correctness."""

from copy import copy
from functools import partial

import pytest
import torch

import flag_train
from benchmark.base import GenericBenchmark
from benchmark.cases import BenchmarkCasePlan
from tests.megatron.test_grouped_linear import (
    CASES,
    DTYPES,
    OP_NAME,
    GroupedLinear,
    backward_reference,
    make_inputs,
    make_reference_module,
    reference,
)


class OperatorBenchmark(GenericBenchmark):
    def set_dtypes(self, user_desired_dtypes):
        super().set_dtypes(user_desired_dtypes)
        if (
            not self.is_backward
            and flag_train.vendor_name == "hygon"
            and GroupedLinear is not None
        ):
            self.to_bench_dtypes = [
                dtype
                for dtype in self.to_bench_dtypes
                if dtype not in (torch.float16, torch.bfloat16)
            ]
            if not self.to_bench_dtypes:
                pytest.skip(
                    "Hygon TransformerEngine GroupedLinear requires the gfx936 hipBLASLt Tensile library"
                )

    def get_latency(self, op, *args, _reference_candidate=False, **kwargs):
        if not self.is_backward and (op is reference or _reference_candidate):
            kwargs["module"] = make_reference_module(*args, **kwargs)
        return super().get_latency(
            op, *args, _reference_candidate=_reference_candidate, **kwargs
        )

    def _prepare_derivative(self, out, args):
        derivative, inputs = super()._prepare_derivative(out, args)
        node = out.grad_fn
        if not hasattr(node, "backward_objects"):
            return derivative, inputs

        # TE 2.21 releases non-tensor state even on a retained graph.
        state, tensors = node.backward_objects, node.tensor_objects

        def repeat():
            node.backward_objects = copy(state)
            node.tensor_objects = tensors
            return derivative()

        return repeat, inputs

    def set_more_shapes(self):
        return []

    def set_shapes(self, shape_file=None):
        self.shapes = [()]


def _shapes(case):
    n = case.rows
    h = case.width
    mode = case.variant
    return {
        "inp": [n, h],
        "m_splits": [3],
        "weights": [3, h // 2, h],
        "biases": [3, h // 2] if mode == "biased" else None,
    }


def _params(case):
    n = case.rows
    return dict(m_splits=[n // 4, n // 4, n // 2])


def _plans(_shape, _dtype, *, stage="call"):
    for case in CASES:
        if not case.correctness_only:
            yield BenchmarkCasePlan(
                shape=_shapes(case),
                params={**_params(case), "variant": case.variant, "stage": stage},
                builder_args=(case,),
            )


def _build(plan, dtype, device):
    args = make_inputs(plan.builder_args[0], dtype, device)
    return args


def _run_benchmark(*, is_backward):
    bench = OperatorBenchmark(
        op_name=OP_NAME,
        torch_op=backward_reference if is_backward else reference,
        dtypes=list(DTYPES),
        is_backward=is_backward,
        case_fn=partial(_plans, stage="backward") if is_backward else _plans,
        build_inputs_fn=_build,
    )
    bench.set_train(flag_train.megatron.grouped_linear)
    bench.run()


@pytest.mark.grouped_linear
def test_grouped_linear_benchmark():
    _run_benchmark(is_backward=False)


@pytest.mark.grouped_linear_backward
def test_grouped_linear_backward_benchmark():
    _run_benchmark(is_backward=True)
