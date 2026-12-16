// RUN: akg-opt %s -pypto-sink-tile | FileCheck %s

// A tile chain (load -> cast -> maximum -> cmp -> tile_full -> select) defined
// before the spmd but used only inside it must move into the region: the pypto
// DSL lowers the spmd into a standalone InCore function that rejects
// tile-typed captures. Constants feeding the region sink as well.
// CHECK-LABEL: func.func @sink_mask_chain
// CHECK-NOT: pypto.load %arg0
// CHECK: pypto.spmd (%{{.*}}) in (4) {
// CHECK-NEXT: %{{.*}} = pypto.constant "0" : i32
// CHECK-NEXT: %{{.*}} = pypto.load %arg0[%{{.*}}] : memref<1xi64> -> !pypto.tile<i64, [1]>
// CHECK-NEXT: %{{.*}} = pypto.cast %{{.*}} {saturation_mode = "off"} : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
// CHECK-NEXT: %{{.*}} = pypto.tile_full "1" : !pypto.tile<i32, [1]>
// CHECK-NEXT: %{{.*}} = pypto.maximum
// CHECK-NEXT: %{{.*}} = pypto.cmp  ne
// CHECK-NEXT: %{{.*}} = pypto.tile_full "1" : !pypto.tile<i32, [1]>
// CHECK-NEXT: %{{.*}} = pypto.tile_full "0" : !pypto.tile<i32, [1]>
// CHECK-NEXT: %{{.*}} = pypto.select
// CHECK-NEXT: %{{.*}} = pypto.cast %{{.*}} : !pypto.tile<i32, [1]> to !pypto.tile<i8, [1]>
// CHECK-NEXT: %{{.*}} = pypto.cmp  ne, %{{.*}}, %{{.*}} : !pypto.tile<i32, [1]>, i32 -> !pypto.tile<i1, [1]>
// CHECK-NEXT: }
func.func @sink_mask_chain(%arg0: memref<1xi64>) {
  %c0 = arith.constant 0 : index
  %zero = pypto.constant "0" : i32
  %load = pypto.load %arg0[%c0] : memref<1xi64> -> !pypto.tile<i64, [1]>
  %cast = pypto.cast %load {saturation_mode = "off"} : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
  %one = pypto.tile_full "1" : !pypto.tile<i32, [1]>
  %max = pypto.maximum %cast, %one : !pypto.tile<i32, [1]>, !pypto.tile<i32, [1]> to !pypto.tile<i32, [1]>
  %cmp = pypto.cmp  ne, %max, %cast : !pypto.tile<i32, [1]>, !pypto.tile<i32, [1]> -> !pypto.tile<i1, [1]>
  %true = pypto.tile_full "1" : !pypto.tile<i32, [1]>
  %false = pypto.tile_full "0" : !pypto.tile<i32, [1]>
  %sel = pypto.select %cmp, %true, %false : !pypto.tile<i1, [1]>, !pypto.tile<i32, [1]>, !pypto.tile<i32, [1]> to !pypto.tile<i32, [1]>
  pypto.spmd (%block) in (4) {
    %narrow = pypto.cast %sel : !pypto.tile<i32, [1]> to !pypto.tile<i8, [1]>
    %used = pypto.cmp  ne, %sel, %zero : !pypto.tile<i32, [1]>, i32 -> !pypto.tile<i1, [1]>
  }
  return
}

// A chain whose result also feeds code outside the spmd must stay put: moving
// it would break the outside user's dominance.
// CHECK-LABEL: func.func @keep_shared_chain
// CHECK: %{{.*}} = pypto.load %arg0
// CHECK: pypto.spmd
// CHECK: %{{.*}} = pypto.cast %{{.*}} : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
// CHECK: pypto.store %{{.*}}
func.func @keep_shared_chain(%arg0: memref<1xi64>, %arg1: memref<1xi64>) {
  %c0 = arith.constant 0 : index
  %load = pypto.load %arg0[%c0] : memref<1xi64> -> !pypto.tile<i64, [1]>
  pypto.spmd (%block) in (4) {
    %inner = pypto.cast %load : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
  }
  %outer = pypto.cast %load : !pypto.tile<i64, [1]> to !pypto.tile<i64, [1]>
  pypto.store %outer, %arg1[%c0] : !pypto.tile<i64, [1]>, memref<1xi64>
  return
}

// A value consumed by a later op outside the spmd must stay put, and so must
// every op that only feeds it: their sole user is not sinking either.
// CHECK-LABEL: func.func @keep_chain_with_outside_consumer
// CHECK: %{{.*}} = pypto.maximum
// CHECK-NOT: pypto.spmd
// CHECK: %{{.*}} = pypto.cmp
// CHECK: pypto.spmd
// CHECK: %{{.*}} = pypto.cast %{{.*}} : !pypto.tile<i1, [1]> to !pypto.tile<i8, [1]>
func.func @keep_chain_with_outside_consumer(%arg0: memref<1xi64>, %arg1: memref<1xi64>) {
  %c0 = arith.constant 0 : index
  %load = pypto.load %arg0[%c0] : memref<1xi64> -> !pypto.tile<i64, [1]>
  %cast = pypto.cast %load {saturation_mode = "off"} : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
  %one = pypto.tile_full "1" : !pypto.tile<i32, [1]>
  %max = pypto.maximum %cast, %one : !pypto.tile<i32, [1]>, !pypto.tile<i32, [1]> to !pypto.tile<i32, [1]>
  %cmp = pypto.cmp  ne, %max, %cast : !pypto.tile<i32, [1]>, !pypto.tile<i32, [1]> -> !pypto.tile<i1, [1]>
  pypto.spmd (%block) in (4) {
    %inner = pypto.cast %cmp : !pypto.tile<i1, [1]> to !pypto.tile<i8, [1]>
  }
  %false = pypto.tile_full "0" : !pypto.tile<i32, [1]>
  %true = pypto.tile_full "1" : !pypto.tile<i32, [1]>
  %outer = pypto.select %cmp, %true, %false : !pypto.tile<i1, [1]>, !pypto.tile<i32, [1]>, !pypto.tile<i32, [1]> to !pypto.tile<i32, [1]>
  pypto.store %outer, %arg1[%c0] : !pypto.tile<i32, [1]>, memref<1xi64>
  return
}

// A producer shared with code outside the spmd stays out, while the consumer
// that only feeds the region still moves in.
// CHECK-LABEL: func.func @sink_consumer_of_shared_producer
// CHECK: %{{.*}} = pypto.load %arg0
// CHECK-NOT: pypto.spmd
// CHECK: pypto.store %{{.*}}, %arg1
// CHECK: pypto.spmd
// CHECK-NEXT: %{{.*}} = pypto.cast %{{.*}} {saturation_mode = "off"} : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
// CHECK-NEXT: %{{.*}} = pypto.cast %{{.*}} : !pypto.tile<i32, [1]> to !pypto.tile<i8, [1]>
func.func @sink_consumer_of_shared_producer(%arg0: memref<1xi64>, %arg1: memref<1xi64>) {
  %c0 = arith.constant 0 : index
  %load = pypto.load %arg0[%c0] : memref<1xi64> -> !pypto.tile<i64, [1]>
  pypto.store %load, %arg1[%c0] : !pypto.tile<i64, [1]>, memref<1xi64>
  %cast = pypto.cast %load {saturation_mode = "off"} : !pypto.tile<i64, [1]> to !pypto.tile<i32, [1]>
  pypto.spmd (%block) in (4) {
    %inner = pypto.cast %cast : !pypto.tile<i32, [1]> to !pypto.tile<i8, [1]>
  }
  return
}
