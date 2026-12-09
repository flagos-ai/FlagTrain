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
"""MetaX ``deepspeed`` operators.

``mixed_gemm`` is specialised here: this backend lowers bf16 through ``i16``, which the
generic kernel's integer-to-bf16 conversion does not survive.

``fp8_gemm_triton`` is specialised here because the generic rank-one scale
broadcast does not compile on this Triton backend: small row counts keep a
fused kernel that expands the scale rows in registers, while larger ones decode
the weight in a Triton pass and run a tiled Triton GEMM over it.
"""
