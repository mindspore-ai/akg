// RUN: akg-opt %s -pypto-align-shape | FileCheck %s --check-prefix=SHAPE
// RUN: akg-opt %s -pypto-align-shape -convert-pypto-to-emitpy | akg-translate --allow-unregistered-dialect --mlir-to-pypto | FileCheck %s --check-prefix=PYTHON

// A pure row_expand reads a genuine [rows, 1] column: PTOAS allocates it as a
// column tile whose rows * sizeof(dtype) must fill 32 bytes, so the [4, 1] f16
// vector grows to 16 rows, the zero carrier follows, and the vector is never
// packed into a single row the way an arithmetic row_expand member's is.
// SHAPE-LABEL: func.func @row_expand_mask
// SHAPE: %[[ROW:[0-9]+]] = pypto.reshape {{.*}} : !pypto.tile<f16, [16]> to !pypto.tile<f16, [16, 1]>
// SHAPE: %[[CARRIER:[0-9]+]] = pypto.tile_full "0.0"{{.*}} : !pypto.tile<f16, [16, 128]>
// SHAPE: %[[EXPANDED:[0-9]+]] = pypto.row_expand {{.*}}, %[[ROW]] : !pypto.tile<f16, [16, 128]>, !pypto.tile<f16, [16, 1]> to !pypto.tile<f16, [16, 128]>
// SHAPE-NOT: pypto.transpose
// SHAPE-NOT: pypto.row_expand_add

// PYTHON-LABEL: def row_expand_mask(
// PYTHON: pl.row_expand(
// PYTHON-NOT: pl.row_expand_add
// PYTHON-NOT: pl.transpose

// The column twin: the [1, 6] f32 vector grows to 8 columns together with the
// carrier and stays a single row.
// SHAPE-LABEL: func.func @col_expand_mask
// SHAPE: %[[ROW:[0-9]+]] = pypto.reshape {{.*}} : !pypto.tile<f32, [8]> to !pypto.tile<f32, [1, 8]>
// SHAPE: %[[EXPANDED:[0-9]+]] = pypto.col_expand {{.*}}, %[[ROW]] : !pypto.tile<f32, [4, 8]>, !pypto.tile<f32, [1, 8]> to !pypto.tile<f32, [4, 8]>
// SHAPE-NOT: pypto.col_expand_add

// PYTHON-LABEL: def col_expand_mask(
// PYTHON: pl.col_expand(
// PYTHON-NOT: pl.col_expand_add

module {
  emitpy.import import "pypto.language" as "pl"
  func.func @row_expand_mask(%src: memref<4x128xf16>, %mask: memref<4xf16>, %dst: memref<4x128xf16>) attributes {arch = "Ascend910B3", emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel} {
    %c0 = arith.constant 0 : index
    pypto.spmd (%block) in (1) {
      %data = pypto.load %src[%block, %c0] : memref<4x128xf16> -> !pypto.tile<f16, [4, 128]>
      %row = pypto.load %mask[%block] : memref<4xf16> -> !pypto.tile<f16, [4]>
      %vec = pypto.reshape %row : !pypto.tile<f16, [4]> to !pypto.tile<f16, [4, 1]>
      %carrier = pypto.tile_full "0.0" : !pypto.tile<f16, [4, 128]>
      %lifted = pypto.row_expand %carrier, %vec : !pypto.tile<f16, [4, 128]>, !pypto.tile<f16, [4, 1]> to !pypto.tile<f16, [4, 128]>
      %cond = pypto.cmp eq, %data, %lifted : !pypto.tile<f16, [4, 128]>, !pypto.tile<f16, [4, 128]> -> !pypto.tile<i1, [4, 128]>
      %result = pypto.select %cond, %data, %lifted : !pypto.tile<i1, [4, 128]>, !pypto.tile<f16, [4, 128]>, !pypto.tile<f16, [4, 128]> to !pypto.tile<f16, [4, 128]>
      pypto.store %result, %dst[%block, %c0] : !pypto.tile<f16, [4, 128]>, memref<4x128xf16>
    }
    return
  }
  func.func @col_expand_mask(%src: memref<4x6xf32>, %mask: memref<6xf32>, %dst: memref<4x6xf32>) attributes {arch = "Ascend910B3", emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel} {
    %c0 = arith.constant 0 : index
    pypto.spmd (%block) in (1) {
      %data = pypto.load %src[%block, %c0] : memref<4x6xf32> -> !pypto.tile<f32, [4, 6]>
      %row = pypto.load %mask[%c0] : memref<6xf32> -> !pypto.tile<f32, [6]>
      %vec = pypto.reshape %row : !pypto.tile<f32, [6]> to !pypto.tile<f32, [1, 6]>
      %carrier = pypto.tile_full "0.0" : !pypto.tile<f32, [4, 6]>
      %lifted = pypto.col_expand %carrier, %vec : !pypto.tile<f32, [4, 6]>, !pypto.tile<f32, [1, 6]> to !pypto.tile<f32, [4, 6]>
      %cond = pypto.cmp eq, %data, %lifted : !pypto.tile<f32, [4, 6]>, !pypto.tile<f32, [4, 6]> -> !pypto.tile<i1, [4, 6]>
      %result = pypto.select %cond, %data, %lifted : !pypto.tile<i1, [4, 6]>, !pypto.tile<f32, [4, 6]>, !pypto.tile<f32, [4, 6]> to !pypto.tile<f32, [4, 6]>
      pypto.store %result, %dst[%block, %c0] : !pypto.tile<f32, [4, 6]>, memref<4x6xf32>
    }
    return
  }
}
