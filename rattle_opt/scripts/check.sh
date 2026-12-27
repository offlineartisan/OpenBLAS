#!/usr/bin/env bash
# Run from the upstream checkout with the rattle_opt directory present.
set -eu
: "${RATTLE_DSP:?Set RATTLE_DSP to the rattlecage checkout}"
mkdir -p rattle_opt/build
(
  cd rattle_opt
  opts=(--jobs=2 --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs")
  bazel test "${opts[@]}" --nocache_test_results @rattle_dsp_proofs//dsp_core:dsp_core_test //base:openblas_base_test //opt:openblas_opt_test
  bazel build "${opts[@]}" //:openblas_bridge //:libopenblas_rattle.so
)
make NOFORTRAN=1 NO_LAPACK=1 BUILD_BFLOAT16=1 -j2 libs
make -C utest NOFORTRAN=1 NO_LAPACK=1 BUILD_BFLOAT16=1 -j2
gcc -O2 -I. rattle_opt/harness/oracle_and_bench.c libopenblas.a -lm -pthread -o rattle_opt/build/oracle
gcc -O2 -I. -Irattle_opt/include rattle_opt/harness/test_rattle_ffi.c libopenblas.a -Lrattle_opt/bazel-bin -lopenblas_rattle -lm -pthread -o rattle_opt/build/ffi
export OPENBLAS_NUM_THREADS=1
taskset -c 0 rattle_opt/build/oracle --bench native
LD_LIBRARY_PATH="$PWD/rattle_opt/bazel-bin" taskset -c 0 rattle_opt/build/ffi
