// RUN: akg-opt %s -pypto-align-shape | FileCheck %s --check-prefix=SHAPE
// RUN: akg-opt %s -pypto-align-shape -convert-pypto-to-emitpy | akg-translate --allow-unregistered-dialect --mlir-to-pypto | FileCheck %s --check-prefix=PYTHON

module {
  emitpy.import import "pypto.language" as "pl"
  // A loaded i8 row whose 40-byte tile pads to a 32-byte multiple:
  // the allocation rewrite must not name the load window on the unit-axis
  // drop, whose re-viewing slice the runtime cannot match against the
  // sibling's plain window; the runtime carries it through the reshape.
  // SHAPE-LABEL: func.func @and_with_full_mask_padded_row(
  // SHAPE: %[[DATA:[0-9]+]] = pypto.load {{.*}} padded[%c1{{[_0-9]*}}, %c64{{[_0-9]*}}] valid[%c1{{[_0-9]*}}, %[[VALID:[0-9]+]]] : memref<2x40xi8> -> !pypto.tile<i8, [1, 64]>
  // SHAPE: %[[ROW:[0-9]+]] = pypto.reshape %[[DATA]] extents[%c64{{[_0-9]*}}] : !pypto.tile<i8, [1, 64]> to !pypto.tile<i8, [64]>
  // SHAPE-NEXT: %[[WIDE:[0-9]+]] = pypto.cast %[[ROW]] : !pypto.tile<i8, [64]> to !pypto.tile<i32, [64]>
  // SHAPE: %[[NARROWED:[0-9]+]] = pypto.and %[[WIDE]], {{.*}} : {{.*}} to !pypto.tile<i32, [64]>
  // SHAPE: %[[VIEW:[0-9]+]] = pypto.reshape %[[NARROWED]] extents[{{.*}}] valid[%c1{{[_0-9]*}}, %[[VALID]]] : !pypto.tile<i32, [64]> to !pypto.tile<i32, [1, 64]>
  // SHAPE-NEXT: pypto.store %[[VIEW]],

  // PYTHON-LABEL: def and_with_full_mask_padded_row(
  // PYTHON: [[ROW:var_[0-9]+]] = pl.reshape({{[^,]*}}, [64])
  // PYTHON-NEXT: [[WIDE:var_[0-9]+]] = pl.cast([[ROW]], pl.INT32)
  // PYTHON: [[NARROWED:var_[0-9]+]] = pl.and_([[WIDE]],
  // PYTHON-NEXT: [[VIEW:var_[0-9]+]] = pl.reshape([[NARROWED]], [1, 64])
  // PYTHON-NEXT: [[SLICE:var_[0-9]+]] = pl.slice([[VIEW]], [1, 64], [0, 0], valid_shape=[1, var_
  // PYTHON-NEXT: pl.store([[SLICE]],

  func.func @and_with_full_mask_padded_row(%src: memref<2x40xi8>, %dst: memref<1x80xi32>) attributes {arch = "Ascend950PR_9579", emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c40 = arith.constant 40 : index
      pypto.spmd (%block) in (2) {
        %offset = arith.muli %block, %c40 : index
        // Runtime length: 0 on block 0 and 40 on block 1, so it is never a constant.
        %valid = arith.muli %block, %c40 : index
        %data = pypto.load %src[%block, %c0] padded[%c1, %c40] valid[%c1, %valid] : memref<2x40xi8> -> !pypto.tile<i8, [1, 40]>
        %row = pypto.reshape %data : !pypto.tile<i8, [1, 40]> to !pypto.tile<i8, [40]>
        %wide = pypto.cast %row : !pypto.tile<i8, [40]> to !pypto.tile<i32, [40]>
        %full = pypto.tile_full "255" extents[%c40] : !pypto.tile<i32, [40]>
        %mask = pypto.reshape %full extents[%c40] valid[%valid] : !pypto.tile<i32, [40]> to !pypto.tile<i32, [40]>
        %narrowed = pypto.and %wide, %mask : !pypto.tile<i32, [40]>, !pypto.tile<i32, [40]> to !pypto.tile<i32, [40]>
        %view = pypto.reshape %narrowed : !pypto.tile<i32, [40]> to !pypto.tile<i32, [1, 40]>
        pypto.store %view, %dst[%c0, %offset] : !pypto.tile<i32, [1, 40]>, memref<1x80xi32>
      }
      return
    }
}
