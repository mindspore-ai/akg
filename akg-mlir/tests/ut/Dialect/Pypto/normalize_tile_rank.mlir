// RUN: akg-opt %s -pypto-normalize-tile-rank | FileCheck %s

// The load keeps the source-rank tile shape required by the load verifier.
// The pass inserts a leading singleton dimension before the first compute use.
func.func @promote_loaded_tile(%src: !emitpy.opaque<"pl.Tensor[[8], pl.FP32]">) {
  %c0 = arith.constant 0 : index
  %tile = pypto.load %src[%c0] : !emitpy.opaque<"pl.Tensor[[8], pl.FP32]"> -> !pypto.tile<f32, [8]>
  %wide = pypto.cast %tile : !pypto.tile<f32, [8]> to !pypto.tile<f16, [8]>
  %full = pypto.tile_full "0" : !pypto.tile<f16, [8]>
  %sum = pypto.add %wide, %full : !pypto.tile<f16, [8]>, !pypto.tile<f16, [8]> to !pypto.tile<f16, [8]>
  return
}

// CHECK-LABEL: func.func @promote_loaded_tile(
// CHECK: %[[TILE:.*]] = pypto.load
// CHECK-SAME: -> !pypto.tile<f32, [8]>
// CHECK: %[[TILE_2D:.*]] = pypto.reshape %[[TILE]] : !pypto.tile<f32, [8]> to !pypto.tile<f32, [1, 8]>
// CHECK: %[[WIDE:.*]] = pypto.cast %[[TILE_2D]] : !pypto.tile<f32, [1, 8]> to !pypto.tile<f16, [1, 8]>
// CHECK: %[[FULL:.*]] = pypto.tile_full "0" : !pypto.tile<f16, [8]>
// CHECK: %[[FULL_2D:.*]] = pypto.reshape %[[FULL]] : !pypto.tile<f16, [8]> to !pypto.tile<f16, [1, 8]>
// CHECK: %[[SUM:.*]] = pypto.add %[[WIDE]], %[[FULL_2D]] : !pypto.tile<f16, [1, 8]>, !pypto.tile<f16, [1, 8]> to !pypto.tile<f16, [1, 8]>
// CHECK-NOT: pypto.read
// CHECK-NOT: pypto.write
