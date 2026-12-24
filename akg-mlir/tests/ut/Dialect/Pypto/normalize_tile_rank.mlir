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

func.func @normalize_store(%dest: memref<8xf32>, %tile: !pypto.tile<f32, [8]>) {
  %c0 = arith.constant 0 : index
  pypto.store %tile, %dest[%c0] : !pypto.tile<f32, [8]>, memref<8xf32>
  return
}

// CHECK-LABEL: func.func @normalize_store(
// CHECK: %[[DEST_2D:.*]] = pypto.reshape %{{.*}} : memref<8xf32> to memref<1x8xf32>
// CHECK: %[[STORE_TILE:.*]] = pypto.reshape %{{.*}} : !pypto.tile<f32, [8]> to !pypto.tile<f32, [1, 8]>
// CHECK: pypto.store %[[STORE_TILE]], %[[DEST_2D]][%{{.*}}, %{{.*}}] : !pypto.tile<f32, [1, 8]>, memref<1x8xf32>

func.func @normalize_padded_store(%src: memref<1xf32>, %dest: memref<1x1x1xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %tile = pypto.load %src[%c0] padded[%c8] valid[%c1] : memref<1xf32> -> !pypto.tile<f32, [8]>
  pypto.store %tile, %dest[%c0, %c0, %c0] : !pypto.tile<f32, [8]>, memref<1x1x1xf32>
  return
}

// CHECK-LABEL: func.func @normalize_padded_store(
// CHECK: %[[STORE_TILE:.*]] = pypto.reshape %{{.*}} : !pypto.tile<f32, [8]> to !pypto.tile<f32, [1, 8]>
// CHECK: pypto.store %[[STORE_TILE]], %{{.*}}[%{{.*}}, %{{.*}}] : !pypto.tile<f32, [1, 8]>, memref<1x1xf32>

// A row of a 3-D buffer is read and written through the buffer's [64, 4]
// view: the leading offsets fold into the row index and the tile is [1, 8]
// from the load on. The store view keeps naming the live region.
func.func @normalize_rank_reduced_load(%src: memref<16x4x4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %i = arith.constant 2 : index
  pypto.spmd (%blk) in (64) {
    %tile = pypto.load %src[%i, %blk, %c0] padded [%c1, %c1, %c8] valid [%c1, %c1, %c4] : memref<16x4x4xf32> -> !pypto.tile<f32, [1, 1, 8]>
    %row = pypto.reshape %tile : !pypto.tile<f32, [1, 1, 8]> to !pypto.tile<f32, [8]>
    %col = pypto.reshape %row valid [%c1, %c1, %c4] : !pypto.tile<f32, [8]> to !pypto.tile<f32, [1, 1, 8]>
    pypto.store %col, %src[%i, %blk, %c0] : !pypto.tile<f32, [1, 1, 8]>, memref<16x4x4xf32>
  }
  return
}

// CHECK-LABEL: func.func @normalize_rank_reduced_load(
// CHECK-DAG: %{{.*}} = pypto.reshape %arg0 : memref<16x4x4xf32> to memref<64x4xf32>
// CHECK-DAG: %{{.*}} = pypto.reshape %arg0 : memref<16x4x4xf32> to memref<64x4xf32>
// CHECK: pypto.spmd
// CHECK: %[[ROW0:.*]] = arith.addi %{{.*}}, %c2 : index
// CHECK: %[[ROW1:.*]] = arith.muli %[[ROW0]], %{{.*}} : index
// CHECK: %[[ROW:.*]] = arith.addi %[[ROW1]], %{{.*}} : index
// CHECK: %[[TILE:.*]] = pypto.load %{{.*}}[%[[ROW]], %c0] padded[%c1, %c8] valid[%c1, %c4] : memref<64x4xf32> -> !pypto.tile<f32, [1, 8]>
// CHECK: %[[ROW_TILE:.*]] = pypto.reshape %[[TILE]] : !pypto.tile<f32, [1, 8]> to !pypto.tile<f32, [8]>
// CHECK: %[[COL:.*]] = pypto.reshape %[[ROW_TILE]] valid[%c1, %c4] : !pypto.tile<f32, [8]> to !pypto.tile<f32, [1, 8]>
// CHECK: pypto.store %[[COL]], %{{.*}}[%{{.*}}, %c0] : !pypto.tile<f32, [1, 8]>, memref<64x4xf32>
// CHECK-NOT: tile<f32, [1, 1, 8]>

func.func @normalize_row_store(%tile: !pypto.tile<f32, [1, 1, 8]>, %dest: memref<16x4x4xf32>) {
  %c0 = arith.constant 0 : index
  pypto.store %tile, %dest[%c0, %c0, %c0] : !pypto.tile<f32, [1, 1, 8]>, memref<16x4x4xf32>
  return
}

// CHECK-LABEL: func.func @normalize_row_store(
// CHECK: %[[DEST:.*]] = pypto.reshape %arg1 : memref<16x4x4xf32> to memref<64x4xf32>
// CHECK: %[[STORE_TILE:.*]] = pypto.reshape %arg0 : !pypto.tile<f32, [1, 1, 8]> to !pypto.tile<f32, [1, 8]>
// CHECK: pypto.store %[[STORE_TILE]], %[[DEST]][%{{.*}}, %{{.*}}] : !pypto.tile<f32, [1, 8]>, memref<64x4xf32>
