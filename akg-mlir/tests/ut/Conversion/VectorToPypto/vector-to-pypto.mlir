// RUN: akg-opt %s --legalize-npuvector-comparison-broadcast -convert-vector-to-pypto -pypto-sink-tile -convert-pypto-to-emitpy | FileCheck %s --implicit-check-not='!npuvector' --implicit-check-not='unrealized_conversion_cast'
// RUN: akg-opt %s --legalize-npuvector-comparison-broadcast -convert-vector-to-pypto -pypto-sink-tile | FileCheck %s --check-prefix=PYPTO --implicit-check-not='!npuvector' --implicit-check-not='unrealized_conversion_cast'
// RUN: akg-opt %s --legalize-npuvector-comparison-broadcast -convert-vector-to-pypto -pypto-sink-tile | akg-opt -convert-pypto-to-emitpy | FileCheck %s --implicit-check-not='!npuvector' --implicit-check-not='unrealized_conversion_cast'

// FP8 conversion keeps the exact format through constants, tiles and output tensors.
func.func @test_fp8_e4m3fn(%arg0 : !npuvector<1x32xf32>, %arg1 : memref<1x32xf8E4M3FN>, %arg2 : memref<1x32xf32>, %arg3 : memref<1x32xf8E4M3FN>) {
  // CHECK-LABEL: func.func @test_fp8_e4m3fn(
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP8E4M3FN
  // CHECK-SAME: %arg3: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP8E4M3FN
  // CHECK: %[[NARROW:.*]] = emitpy.call_opaque "pl.cast"({{.*}}) {{.*}}"pl.FP8E4M3FN"
  // CHECK: emitpy.call_opaque "pl.store"(%[[NARROW]], %arg1)
  // CHECK: %[[WIDE:.*]] = emitpy.call_opaque "pl.cast"(%[[NARROW]]) {{.*}}"pl.FP32"
  // CHECK: emitpy.call_opaque "pl.store"(%[[WIDE]], %arg2)
  // CHECK: %[[ZERO:.*]] = emitpy.call_opaque "pl.tile.full"() {{.*}}"pl.FP8E4M3FN"{{.*}}"pl.const(0.0, pl.FP8E4M3FN)"
  // CHECK: emitpy.call_opaque "pl.store"(%[[ZERO]], %arg3)
  // PYPTO-LABEL: func.func @test_fp8_e4m3fn(
  // PYPTO: pypto.constant "0.0" : f8E4M3FN
  // PYPTO: %[[NARROW:.*]] = pypto.cast %arg0 : !pypto.tile<f32, [1, 32]> to !pypto.tile<f8E4M3FN, [1, 32]>
  // PYPTO: pypto.store %[[NARROW]], %arg1[{{.*}}] : !pypto.tile<f8E4M3FN, [1, 32]>, memref<1x32xf8E4M3FN>
  // PYPTO: pypto.cast %[[NARROW]] : !pypto.tile<f8E4M3FN, [1, 32]> to !pypto.tile<f32, [1, 32]>
  // PYPTO: pypto.tile_full "0.0" : !pypto.tile<f8E4M3FN, [1, 32]>

  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f8E4M3FN
  %narrow = npuvector.truncf %arg0 : !npuvector<1x32xf32> to !npuvector<1x32xf8E4M3FN>
  npuvector.transfer_write %narrow, %arg1[%c0, %c0] : !npuvector<1x32xf8E4M3FN>, memref<1x32xf8E4M3FN>
  %wide = npuvector.extf %narrow : !npuvector<1x32xf8E4M3FN> to !npuvector<1x32xf32>
  npuvector.transfer_write %wide, %arg2[%c0, %c0] : !npuvector<1x32xf32>, memref<1x32xf32>
  %full = npuvector.broadcast %zero : f8E4M3FN to !npuvector<1x32xf8E4M3FN>
  npuvector.transfer_write %full, %arg3[%c0, %c0] : !npuvector<1x32xf8E4M3FN>, memref<1x32xf8E4M3FN>
  return
}

// -----

// E5M2 must retain its distinct dtype through the same conversion path.
func.func @test_fp8_e5m2(%arg0 : !npuvector<1x32xf32>, %arg1 : memref<1x32xf8E5M2>, %arg2 : memref<1x32xf32>, %arg3 : memref<1x32xf8E5M2>) {
  // CHECK-LABEL: func.func @test_fp8_e5m2(
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP8E5M2
  // CHECK-SAME: %arg3: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP8E5M2
  // CHECK: %[[NARROW:.*]] = emitpy.call_opaque "pl.cast"({{.*}}) {{.*}}"pl.FP8E5M2"
  // CHECK: emitpy.call_opaque "pl.store"(%[[NARROW]], %arg1)
  // CHECK: %[[WIDE:.*]] = emitpy.call_opaque "pl.cast"(%[[NARROW]]) {{.*}}"pl.FP32"
  // CHECK: emitpy.call_opaque "pl.store"(%[[WIDE]], %arg2)
  // CHECK: %[[ZERO:.*]] = emitpy.call_opaque "pl.tile.full"() {{.*}}"pl.FP8E5M2"{{.*}}"pl.const(0.0, pl.FP8E5M2)"
  // CHECK: emitpy.call_opaque "pl.store"(%[[ZERO]], %arg3)
  // PYPTO-LABEL: func.func @test_fp8_e5m2(
  // PYPTO: pypto.constant "0.0" : f8E5M2
  // PYPTO: %[[NARROW:.*]] = pypto.cast %arg0 : !pypto.tile<f32, [1, 32]> to !pypto.tile<f8E5M2, [1, 32]>
  // PYPTO: pypto.store %[[NARROW]], %arg1[{{.*}}] : !pypto.tile<f8E5M2, [1, 32]>, memref<1x32xf8E5M2>
  // PYPTO: pypto.cast %[[NARROW]] : !pypto.tile<f8E5M2, [1, 32]> to !pypto.tile<f32, [1, 32]>
  // PYPTO: pypto.tile_full "0.0" : !pypto.tile<f8E5M2, [1, 32]>

  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f8E5M2
  %narrow = npuvector.truncf %arg0 : !npuvector<1x32xf32> to !npuvector<1x32xf8E5M2>
  npuvector.transfer_write %narrow, %arg1[%c0, %c0] : !npuvector<1x32xf8E5M2>, memref<1x32xf8E5M2>
  %wide = npuvector.extf %narrow : !npuvector<1x32xf8E5M2> to !npuvector<1x32xf32>
  npuvector.transfer_write %wide, %arg2[%c0, %c0] : !npuvector<1x32xf32>, memref<1x32xf32>
  %full = npuvector.broadcast %zero : f8E5M2 to !npuvector<1x32xf8E5M2>
  npuvector.transfer_write %full, %arg3[%c0, %c0] : !npuvector<1x32xf8E5M2>, memref<1x32xf8E5M2>
  return
}

// -----

func.func @test_elementwise(%arg0 : memref<32x32xf32>, %arg1 : memref<32x32xf32>, %arg2 : memref<32x32xf32>) {
  // CHECK-LABEL: func.func @test_elementwise(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg2: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel}
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[V1:.*]] = emitpy.call_opaque "pl.load"
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.add"(%[[V0]], %[[V1]])
  // CHECK: %[[EXP:.*]] = emitpy.call_opaque "pl.exp"(%[[SUM]])
  // CHECK: emitpy.call_opaque "pl.store"(%[[EXP]], %arg2)

  // After the first stage (`convert-vector-to-pypto` alone) the elementwise
  // dataflow stays in the pypto layer with the source result types; the
  // signature keeps its original memref form and the finalize/sweep steps
  // are left to `convert-pypto-to-emitpy`.
  // PYPTO-LABEL: func.func @test_elementwise(
  // PYPTO-SAME: %arg0: memref<32x32xf32>
  // PYPTO-SAME: %arg2: memref<32x32xf32>
  // PYPTO: %[[V0:.*]] = pypto.load %arg0[{{.*}}] : memref<32x32xf32> -> !pypto.tile<f32, [32, 32]>
  // PYPTO: %[[V1:.*]] = pypto.load %arg1[{{.*}}] : memref<32x32xf32> -> !pypto.tile<f32, [32, 32]>
  // PYPTO: %[[SUM:.*]] = pypto.add %[[V0]], %[[V1]] : !pypto.tile<f32, [32, 32]>, !pypto.tile<f32, [32, 32]> to vector<32x32xf32>
  // PYPTO: %[[EXP:.*]] = pypto.exp %[[SUM]] : vector<32x32xf32> to vector<32x32xf32>
  // PYPTO: pypto.store %[[EXP]], %arg2[{{.*}}] : vector<32x32xf32>, memref<32x32xf32>

  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %v0 = vector.transfer_read %arg0[%c0, %c0], %cst : memref<32x32xf32>, vector<32x32xf32>
  %v1 = vector.transfer_read %arg1[%c0, %c0], %cst : memref<32x32xf32>, vector<32x32xf32>
  %sum = arith.addf %v0, %v1 : vector<32x32xf32>
  %exp = math.exp %sum : vector<32x32xf32>
  vector.transfer_write %exp, %arg2[%c0, %c0] : vector<32x32xf32>, memref<32x32xf32>
  return
}

// -----

func.func @test_npuvector_ops(%arg0 : !npuvector<8x16xf32>, %arg1 : f32, %out : memref<f32>) {
  // CHECK-LABEL: func.func @test_npuvector_ops(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Scalar{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg2: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel}
  // Tile parameters cross the kernel boundary as tensors and are loaded
  // back into tiles at the entry.
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[T:.*]] = emitpy.call_opaque "pl.transpose"(%[[V0]])
  // A broadcast scalar feeding the arith mul fuses onto its native
  // tile-first scalar operand: no carrier tile is materialized.
  // CHECK: %[[M:.*]] = emitpy.call_opaque "pl.mul"(%[[T]], %arg1)
  // Reduce both axes on device and store the resulting tile.
  // CHECK: %[[ROW_TMP:.*]] = emitpy.call_opaque "pl.create_tile"()
  // CHECK: %[[ROWS:.*]] = emitpy.call_opaque "pl.row_sum"(%[[M]], %[[ROW_TMP]])
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "pl.reshape"(%[[ROWS]]) {{.*}}[1, 16]
  // CHECK: %[[TMP:.*]] = emitpy.call_opaque "pl.create_tile"()
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.row_sum"(%[[ROW]], %[[TMP]])
  // CHECK-NOT: "pl.read"
  // CHECK-NOT: "pl.write"
  // CHECK: emitpy.call_opaque "pl.store"(%[[SUM]], %{{.*}})

  // The transpose view, the fused scalar operands, the elementwise ops, the
  // scratch tile and the reduction chain all sit in the pypto layer after
  // the first stage.
  // PYPTO-LABEL: func.func @test_npuvector_ops(
  // PYPTO: %[[T:.*]] = pypto.transpose %arg0, 0, 1 : !pypto.tile<f32, [8, 16]> to !pypto.tile<f32, [16, 8]>
  // PYPTO: %[[M:.*]] = pypto.mul %[[T]], %arg1 : !pypto.tile<f32, [16, 8]>, f32 to !pypto.tile<f32, [16, 8]>
  // PYPTO: %[[ROW_TMP:.*]] = pypto.create_tile : <f32, [16, 8]>
  // PYPTO: %[[ROWS:.*]] = pypto.reduction sum, row, %[[M]], %[[ROW_TMP]] : {{.*}} -> !pypto.tile<f32, [16, 1]>
  // PYPTO: %[[ROW:.*]] = pypto.reshape %[[ROWS]] : !pypto.tile<f32, [16, 1]> to !pypto.tile<f32, [1, 16]>
  // PYPTO: %[[TMP:.*]] = pypto.create_tile : <f32, [1, 16]>
  // PYPTO: %[[SUM:.*]] = pypto.reduction sum, row, %[[ROW]], %[[TMP]] : {{.*}} -> !pypto.tile<f32, [1, 1]>
  // PYPTO-NOT: pypto.read
  // PYPTO-NOT: pypto.write
  // PYPTO-NOT: pypto.read
  // PYPTO-NOT: pypto.write

  %b = npuvector.broadcast %arg1 : f32 to !npuvector<16x8xf32>
  %t = npuvector.transpose %arg0, [1, 0] : !npuvector<8x16xf32> to !npuvector<16x8xf32>
  %m = arith.mulf %t, %b : !npuvector<16x8xf32>
  %r = npuvector.reduction <add>, %m : !npuvector<16x8xf32> into !npuvector.f32
  %view = memref.expand_shape %out [] output_shape [1] : memref<f32> into memref<1xf32>
  %c0 = arith.constant 0 : index
  npuvector.transfer_write %r, %view[%c0] : !npuvector.f32, memref<1xf32>
  return
}

// -----

func.func @test_scalar_broadcast_fusion(%arg0 : memref<1x32xf32>, %arg1 : memref<1x32xf32>, %arg2 : memref<1x32xf32>) {
  // CHECK-LABEL: func.func @test_scalar_broadcast_fusion(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel
  // A literal scalar broadcast feeding a comparison's rhs and a select's
  // true branch -- the relu-style where(a <= 0, 0, b) shape -- fuses into
  // the scalar operand form; no carrier tile is materialized.
  // CHECK-NOT: "pl.tile.full"
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[V1:.*]] = emitpy.call_opaque "pl.load"(%arg1)
  // CHECK: %[[C:.*]] = emitpy.call_opaque "pl.tile.cmps"(%[[V0]]) {{.*}}pl.const(0.0, pl.FP32)
  // CHECK: %[[LANES:.*]] = emitpy.call_opaque "pl.tile.select"(%[[C]],
  // CHECK: %[[INV:.*]] = emitpy.call_opaque "pl.tile.cmps"(%[[LANES]])
  // CHECK: emitpy.call_opaque "pl.tile.select"(%[[INV]], %[[V1]]) {{.*}}pl.const(0.0, pl.FP32)
  // CHECK: emitpy.call_opaque "pl.store"

  // PYPTO-LABEL: func.func @test_scalar_broadcast_fusion(
  // PYPTO: %[[CST:.*]] = pypto.constant "0.0" : f32
  // PYPTO: %[[V0:.*]] = pypto.load %arg0[{{.*}}] : memref<1x32xf32> -> !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[V1:.*]] = pypto.load %arg1[{{.*}}] : memref<1x32xf32> -> !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[CMP:.*]] = pypto.cmp {{ *}}le, %[[V0]], %[[CST]] : !pypto.tile<f32, [1, 32]>, f32 -> !pypto.tile<i1, [1, 32]>
  // PYPTO: %[[LANES:.*]] = pypto.select %[[CMP]],
  // PYPTO: %[[INV:.*]] = pypto.cmp eq, %[[LANES]],
  // PYPTO: pypto.select %[[INV]], %[[V1]], {{.*}} : !pypto.tile<i1, [1, 32]>, !pypto.tile<f32, [1, 32]>, f32
  // PYPTO: pypto.store {{.*}}, %arg2[{{.*}}]

  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %b = npuvector.broadcast %cst : f32 to !npuvector<1x32xf32>
  %v0 = npuvector.transfer_read %arg0[%c0, %c0], %cst : memref<1x32xf32>, !npuvector<1x32xf32>
  %v1 = npuvector.transfer_read %arg1[%c0, %c0], %cst : memref<1x32xf32>, !npuvector<1x32xf32>
  %cmp = npuvector.cmpf ole, %v0, %b : !npuvector<1x32xf32> to !npuvector<1x32xi1>
  %sel = npuvector.select %cmp, %b, %v1 : !npuvector<1x32xi1>, !npuvector<1x32xf32>
  npuvector.transfer_write %sel, %arg2[%c0, %c0] : !npuvector<1x32xf32>, memref<1x32xf32>
  return
}

// -----

func.func @test_scalar_broadcast_no_fusion(%arg0 : memref<1x32xf32>, %arg1 : memref<1x32xf32>, %arg2 : memref<1x32xf32>) {
  // CHECK-LABEL: func.func @test_scalar_broadcast_no_fusion(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[V1:.*]] = emitpy.call_opaque "pl.load"(%arg1)
  // The broadcast sits on the comparison's lhs: its scalar is read out of
  // the converted tile and the comparison takes the tile-scalar form, with
  // the operands swapped and the predicate inverted. No carrier tile is
  // needed for the comparison.
  // CHECK: %[[C:.*]] = emitpy.call_opaque "pl.tile.cmps"(%[[V0]])
  // CHECK: %[[LANES:.*]] = emitpy.call_opaque "pl.tile.select"(%[[C]],
  // CHECK: %[[INV:.*]] = emitpy.call_opaque "pl.tile.cmps"(%[[LANES]])
  // CHECK: emitpy.call_opaque "pl.tile.select"(%[[INV]], %[[V1]])
  // CHECK: emitpy.call_opaque "pl.store"

  // PYPTO-LABEL: func.func @test_scalar_broadcast_no_fusion(
  // PYPTO: %[[V0:.*]] = pypto.load %arg0[{{.*}}] : memref<1x32xf32> -> !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[V1:.*]] = pypto.load %arg1[{{.*}}] : memref<1x32xf32> -> !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[CMP:.*]] = pypto.cmp {{ *}}ge, %[[V0]], {{.*}} : !pypto.tile<f32, [1, 32]>, f32 -> !pypto.tile<i1, [1, 32]>
  // PYPTO: %[[LANES:.*]] = pypto.select %[[CMP]],
  // PYPTO: %[[INV:.*]] = pypto.cmp eq, %[[LANES]],
  // PYPTO: pypto.select %[[INV]], %[[V1]], {{.*}} : !pypto.tile<i1, [1, 32]>, !pypto.tile<f32, [1, 32]>, f32
  // PYPTO: pypto.store {{.*}}, %arg2[{{.*}}]

  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %v0 = npuvector.transfer_read %arg0[%c0, %c0], %cst : memref<1x32xf32>, !npuvector<1x32xf32>
  %v1 = npuvector.transfer_read %arg1[%c0, %c0], %cst : memref<1x32xf32>, !npuvector<1x32xf32>
  %b = npuvector.broadcast %cst : f32 to !npuvector<1x32xf32>
  %cmp = npuvector.cmpf ole, %b, %v0 : !npuvector<1x32xf32> to !npuvector<1x32xi1>
  %sel = npuvector.select %cmp, %b, %v1 : !npuvector<1x32xi1>, !npuvector<1x32xf32>
  npuvector.transfer_write %sel, %arg2[%c0, %c0] : !npuvector<1x32xf32>, memref<1x32xf32>
  return
}

// -----

func.func @test_scalar_broadcast_div_fusion(%arg0 : memref<1x8xf32>, %arg1 : memref<1x8xf32>) {
  // CHECK-LABEL: func.func @test_scalar_broadcast_div_fusion(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel
  // CHECK: %[[C:.*]] = emitpy.call_opaque "pl.const"() {{.*}}"2.0"{{.*}}pl.FP32
  // CHECK-NOT: "pl.tile.full"
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK-NOT: "pl.tile.full"
  // CHECK: %[[R:.*]] = emitpy.call_opaque "pl.recip"(%[[V0]])
  // CHECK: %[[Q:.*]] = emitpy.call_opaque "pl.mul"(%[[R]], %[[C]])
  // CHECK: %[[UPPER:.*]] = emitpy.call_opaque "pl.minimums"(%[[Q]], {{.*}})
  // CHECK: %[[CLAMPED:.*]] = emitpy.call_opaque "pl.maximums"(%[[UPPER]], {{.*}})
  // CHECK-NOT: "pl.tile.full"
  // CHECK: emitpy.call_opaque "pl.store"(%[[CLAMPED]], %arg1)

  // PYPTO-LABEL: func.func @test_scalar_broadcast_div_fusion(
  // PYPTO: %[[CST:.*]] = pypto.constant "2.0" : f32
  // PYPTO: %[[V0:.*]] = pypto.load %arg0[{{.*}}] : memref<1x8xf32> -> !pypto.tile<f32, [1, 8]>
  // PYPTO: %[[RECIP:.*]] = pypto.recip %[[V0]] : !pypto.tile<f32, [1, 8]> to !pypto.tile<f32, [1, 8]>
  // PYPTO: %[[Q:.*]] = pypto.mul %[[RECIP]], %[[CST]] : !pypto.tile<f32, [1, 8]>, f32 to !pypto.tile<f32, [1, 8]>
  // PYPTO: %[[UPPER:.*]] = pypto.minimums %[[Q]], {{.*}} : !pypto.tile<f32, [1, 8]>, f32 to !pypto.tile<f32, [1, 8]>
  // PYPTO: %[[CLAMPED:.*]] = pypto.maximums %[[UPPER]], {{.*}} : !pypto.tile<f32, [1, 8]>, f32 to !pypto.tile<f32, [1, 8]>
  // PYPTO: pypto.store %[[CLAMPED]], %arg1[{{.*}}]

  %c0 = arith.constant 0 : index
  %cst = arith.constant 2.0 : f32
  %lo = arith.constant -2.0 : f32
  %hi = arith.constant 3.0 : f32
  %b = npuvector.broadcast %cst : f32 to !npuvector<1x8xf32>
  %lower = npuvector.broadcast %lo : f32 to !npuvector<1x8xf32>
  %upper = npuvector.broadcast %hi : f32 to !npuvector<1x8xf32>
  %v0 = npuvector.transfer_read %arg0[%c0, %c0], %cst : memref<1x8xf32>, !npuvector<1x8xf32>
  %q = arith.divf %b, %v0 : !npuvector<1x8xf32>
  %capped = arith.minimumf %upper, %q : !npuvector<1x8xf32>
  %clamped = arith.maximumf %capped, %lower : !npuvector<1x8xf32>
  npuvector.transfer_write %clamped, %arg1[%c0, %c0] : !npuvector<1x8xf32>, memref<1x8xf32>
  return
}

// -----

func.func @test_partial_reduction_and_casts(%arg0 : !npuvector<4x8xi32>) -> !npuvector<8xi32> {
  // CHECK-LABEL: func.func @test_partial_reduction_and_casts(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.INT32
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.INT32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // Partial reductions consume a scratch tile.
  // CHECK: %[[TMP:.*]] = emitpy.call_opaque "pl.create_tile"()
  // CHECK: %[[R:.*]] = emitpy.call_opaque "pl.col_max"(%[[V0]], %[[TMP]])
  // The column reduction keeps [1, 8], then reshapes to the aligned
  // rank-1 result before the dtype casts and output store.
  // CHECK: %[[RR:.*]] = emitpy.call_opaque "pl.reshape"(%[[R]])
  // CHECK: %[[E:.*]] = emitpy.call_opaque "pl.cast"(%[[RR]]) {{.*}}"pl.INT64"
  // CHECK: %[[W:.*]] = emitpy.call_opaque "pl.cast"(%[[E]]) {{.*}}"pl.INT32"
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, {{.*}})

  // PYPTO-LABEL: func.func @test_partial_reduction_and_casts(
  // PYPTO: %[[TMP:.*]] = pypto.create_tile : <i32, [4, 8]>
  // PYPTO: %[[R:.*]] = pypto.reduction max, col, %arg0, %[[TMP]] : !pypto.tile<i32, [4, 8]>, {{.*}} -> !pypto.tile<i32, [8]>
  // PYPTO: %[[E:.*]] = pypto.cast %[[R]] : !pypto.tile<i32, [8]> to !pypto.tile<i64, [8]>
  // PYPTO: %[[W:.*]] = pypto.cast %[[E]] {saturation_mode = "off"} : !pypto.tile<i64, [8]> to !pypto.tile<i32, [8]>
  // PYPTO: pypto.store {{.*}}, %arg1[{{.*}}] : !pypto.tile<i32, [8]>, memref<8xi32>

  %r = npuvector.reduction <maxsi>, %arg0 {reduction_dims = array<i64: 0>} : !npuvector<4x8xi32> into !npuvector<8xi32>
  %e = npuvector.extsi %r : !npuvector<8xi32> to !npuvector<8xi64>
  %w = npuvector.trunci %e : !npuvector<8xi64> to !npuvector<8xi32>
  return %w : !npuvector<8xi32>
}

// -----

func.func @test_rank1_full_reduction(%arg0 : !npuvector<3072xf32>, %out : memref<f32>) {
  // CHECK-LABEL: func.func @test_rank1_full_reduction(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // Reshape the rank-1 input to a single row and reduce it on device.
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "pl.reshape"(%[[V0]]) {{.*}}[1, 3072]
  // CHECK: %[[TMP:.*]] = emitpy.call_opaque "pl.create_tile"()
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.row_sum"(%[[ROW]], %[[TMP]])
  // CHECK-NOT: "pl.read"
  // CHECK-NOT: "pl.write"
  // CHECK: emitpy.call_opaque "pl.store"(%[[SUM]], %{{.*}})

  // PYPTO-LABEL: func.func @test_rank1_full_reduction(
  // PYPTO: %[[ROW:.*]] = pypto.reshape %arg0 : !pypto.tile<f32, [3072]> to !pypto.tile<f32, [1, 3072]>
  // PYPTO: %[[TMP:.*]] = pypto.create_tile : <f32, [1, 3072]>
  // PYPTO: %[[SUM:.*]] = pypto.reduction sum, row, %[[ROW]], %[[TMP]] : {{.*}} -> !pypto.tile<f32, [1, 1]>
  // PYPTO-NOT: pypto.read
  // PYPTO-NOT: pypto.write
  // PYPTO-NOT: pypto.read
  // PYPTO-NOT: pypto.write

  %r = npuvector.reduction <add>, %arg0 : !npuvector<3072xf32> into !npuvector.f32
  %view = memref.expand_shape %out [] output_shape [1] : memref<f32> into memref<1xf32>
  %c0 = arith.constant 0 : index
  npuvector.transfer_write %r, %view[%c0] : !npuvector.f32, memref<1xf32>
  return
}

// -----

func.func @test_select_alloc(%arg0 : vector<8xf32>, %arg1 : vector<8xf32>) -> memref<8xf32> {
  // CHECK-LABEL: func.func @test_select_alloc(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg2: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 2>, emitpy.pypto_kernel}
  // CHECK: %[[V0:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[V1:.*]] = emitpy.call_opaque "pl.load"(%arg1)
  // The appended output parameter is rewritten into a [1, 8] memref view:
  // the tile store needs a memref destination.
  // Splat tile constants map onto pl.tile.full.
  // CHECK: %[[C:.*]] = emitpy.call_opaque "pl.tile.full"()
  // CHECK: %[[CMP:.*]] = emitpy.call_opaque "pl.cmp"(%[[V0]], %[[V1]])
  // pl.tile.select is the composite form: the runtime synthesizes the
  // architecture-defined scratch tile.
  // CHECK: %[[SEL:.*]] = emitpy.call_opaque "pl.tile.select"(%[[CMP]], %[[V0]], %[[C]])
  // The allocation became an appended output parameter, presented as a [1, 8]
  // tensor because tile stores need a 2D destination; the tile is reshaped
  // through the matching view and stored into it.
  // CHECK: emitpy.call_opaque "pl.store"(%[[SEL]], %arg2)

  // The splat constant, the comparison, the select and the store side
  // with its [1, 8] reshape glue all ride in the pypto layer after the
  // first stage.
  // PYPTO-LABEL: func.func @test_select_alloc(
  // PYPTO: %[[C:.*]] = pypto.tile_full "1.0" : vector<8xf32>
  // PYPTO: %[[CMP:.*]] = pypto.cmp lt, %arg0, %arg1 : vector<8xf32>, vector<8xf32> -> vector<8xi1>
  // PYPTO: %[[SEL:.*]] = pypto.select %[[CMP]], %arg0, %[[C]] : vector<8xi1>, vector<8xf32>, vector<8xf32> to vector<8xf32>

  %c = arith.constant dense<1.0> : vector<8xf32>
  %cmp = arith.cmpf olt, %arg0, %arg1 : vector<8xf32>
  %sel = arith.select %cmp, %arg0, %c : vector<8xi1>, vector<8xf32>
  %buf = memref.alloc() : memref<8xf32>
  %c0 = arith.constant 0 : index
  vector.transfer_write %sel, %buf[%c0] : vector<8xf32>, memref<8xf32>
  return %buf : memref<8xf32>
}

// -----

func.func @test_spmd_tile_loop(%arg0 : memref<1024x1024xf32>, %arg1 : memref<1024x1024xf32>) {
  // CHECK-LABEL: func.func @test_spmd_tile_loop(
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // scf.parallel becomes an SPMD launch; the block argument is the core
  // index, computed against the entry-block literals.
  // CHECK: emitpy.spmd_scope (%{{.+}}) in (64) {
  // The pypto layer prints the structured ops scf-style: the block index
  // and the induction variable are bound inline, without ^bb0 headers.
  // PYPTO: pypto.spmd (%{{.+}}) in (64) {
  // PYPTO: pypto.range %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} {
  // Scalar index math stays arith (pypto is a tile dialect) and lowers
  // onto infix pseudo-callees named after the arith ops.
  // CHECK: %[[ROW0:.*]] = emitpy.call_opaque "muli"(%{{.+}}, %{{.+}}) : (index, index) -> index
  // scf.for becomes a pl.range tile loop.
  // CHECK: emitpy.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} : index {
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "addi"(%[[ROW0]], %{{.+}}) : (index, index) -> index
  // Loop-dependent offsets are referenced by operand index inside the list.
  // CHECK: emitpy.call_opaque "pl.load"(%arg0, %[[ROW]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, #emitpy.opaque<"{{\[8, 1024\]}}">
  // CHECK: emitpy.call_opaque "pl.store"(%{{.+}}, %arg1, %[[ROW]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, 1 : index]

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  %cf0 = arith.constant 0.0 : f32
  scf.parallel (%blk) = (%c0) to (%c64) step (%c1) {
    %row0 = arith.muli %blk, %c16 : index
    scf.for %t = %c0 to %c2 step %c1 {
      %t8 = arith.muli %t, %c8 : index
      %row = arith.addi %row0, %t8 : index
      %v = vector.transfer_read %arg0[%row, %c0], %cf0 : memref<1024x1024xf32>, vector<8x1024xf32>
      vector.transfer_write %v, %arg1[%row, %c0] : vector<8x1024xf32>, memref<1024x1024xf32>
    }
  }
  return
}

// -----

func.func @test_spmd_forall_grid(%arg0 : memref<1024x1024xf32>, %arg1 : memref<1024x1024xf32>) {
  // CHECK-LABEL: func.func @test_spmd_forall_grid(
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // A single-induction scf.forall becomes the same SPMD launch as
  // scf.parallel; the block argument is the core index.
  // CHECK: emitpy.spmd_scope (%{{.+}}) in (64) {
  // CHECK: %[[ROW0:.*]] = emitpy.call_opaque "muli"(%{{.+}}, %{{.+}}) : (index, index) -> index
  // CHECK: emitpy.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} : index {
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "addi"(%[[ROW0]], %{{.+}}) : (index, index) -> index
  // CHECK: emitpy.call_opaque "pl.load"(%arg0, %[[ROW]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, #emitpy.opaque<"{{\[8, 1024\]}}">
  // CHECK: emitpy.call_opaque "pl.store"(%{{.+}}, %arg1, %[[ROW]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, 1 : index]

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %cf0 = arith.constant 0.0 : f32
  scf.forall (%blk) = (0) to (64) step (1) {
    %row0 = arith.muli %blk, %c16 : index
    scf.for %t = %c0 to %c2 step %c1 {
      %t8 = arith.muli %t, %c8 : index
      %row = arith.addi %row0, %t8 : index
      %v = vector.transfer_read %arg0[%row, %c0], %cf0 : memref<1024x1024xf32>, vector<8x1024xf32>
      vector.transfer_write %v, %arg1[%row, %c0] : vector<8x1024xf32>, memref<1024x1024xf32>
    }
    scf.forall.in_parallel {
    }
  }
  return
}

// -----

func.func @test_spmd_forall_dynamic_bounds(%arg0 : memref<1024x1024xf32>, %arg1 : memref<1024x1024xf32>) {
  // CHECK-LABEL: func.func @test_spmd_forall_dynamic_bounds(
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // forall keeps its bounds as dynamic operands in this spelling; the grid
  // still folds them into the same constant SPMD launch.
  // CHECK: emitpy.spmd_scope (%{{.+}}) in (64) {
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "muli"(%{{.+}}, %{{.+}}) : (index, index) -> index
  // CHECK: emitpy.call_opaque "pl.load"(%arg0, %[[ROW]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, #emitpy.opaque<"{{\[8, 1024\]}}">
  // CHECK: emitpy.call_opaque "pl.store"(%{{.+}}, %arg1, %[[ROW]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, 1 : index]

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %c16 = arith.constant 16 : index
  %cf0 = arith.constant 0.0 : f32
  scf.forall (%blk) = (%c0) to (%c64) step (%c1) {
    %row = arith.muli %blk, %c16 : index
    %v = vector.transfer_read %arg0[%row, %c0], %cf0 : memref<1024x1024xf32>, vector<8x1024xf32>
    vector.transfer_write %v, %arg1[%row, %c0] : vector<8x1024xf32>, memref<1024x1024xf32>
    scf.forall.in_parallel {
    }
  }
  return
}

// -----

// A loop-invariant splat defined before the forall lowers to a pypto
// tile_full outside the spmd region. The DSL lowers `with pl.spmd(N):`
// into a standalone InCore function that cannot capture tile values, so
// the conversion sinks the tile_full into the region (right before its
// first user).
func.func @test_spmd_sink_tile_full(%arg0 : memref<1024xf32>, %arg1 : memref<1024xf32>) {
  // CHECK-LABEL: func.func @test_spmd_sink_tile_full(
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // CHECK: emitpy.spmd_scope (%{{.+}}) in (1) {
  // CHECK: emitpy.call_opaque "pl.load"
  // CHECK: emitpy.call_opaque "pl.tile.full"
  // CHECK: emitpy.call_opaque "pl.add"
  // CHECK: emitpy.call_opaque "pl.store"
  // The tile_full must be created inside the region, never before it.
  // PYPTO-NOT: pypto.tile_full
  // PYPTO: pypto.spmd (%{{.+}}) in (1) {
  // PYPTO: pypto.load
  // PYPTO: pypto.tile_full
  // PYPTO: pypto.add
  // PYPTO: pypto.store

  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %zero = arith.constant dense<0.0> : vector<1024xf32>
  scf.forall (%blk) = (0) to (1) step (1) {
    %v = vector.transfer_read %arg0[%c0], %cf0 : memref<1024xf32>, vector<1024xf32>
    %sum = arith.addf %v, %zero : vector<1024xf32>
    vector.transfer_write %sum, %arg1[%c0] : vector<1024xf32>, memref<1024xf32>
    scf.forall.in_parallel {
    }
  }
  return
}

// -----

// The bufferization routes stores through reshaped views of parameters: a
// transfer_write into a view of an argument still makes that argument an
// output.
func.func @test_store_through_view(%arg0 : memref<64x64xi32>, %arg1 : memref<64x64xi32>) {
  // CHECK-LABEL: func.func @test_store_through_view(
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // CHECK: %[[RIN:.*]] = emitpy.call_opaque "pl.reshape"(%arg0)
  // CHECK: %[[ROUT:.*]] = emitpy.call_opaque "pl.reshape"(%arg1)
  // The tile store needs a 2D memref destination: the flat output view is
  // reshaped again into a [1, 4096] memref.
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, %[[ROUT]])

  // The collapse views of the parameters, the [1, N] store-destination
  // reshape and the tile store all ride in the pypto layer after the
  // first stage.
  // PYPTO-LABEL: func.func @test_store_through_view(
  // PYPTO: %[[RIN:.*]] = pypto.reshape %arg0 : memref<64x64xi32> to memref<4096xi32>
  // PYPTO: %[[ROUT:.*]] = pypto.reshape %arg1 : memref<64x64xi32> to memref<4096xi32>
  // PYPTO: pypto.store {{.*}}, %[[ROUT]][{{.*}}] : !pypto.tile<i32, [86]>, memref<4096xi32>

  %c0 = arith.constant 0 : index
  %c86 = arith.constant 86 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %flat_in = memref.collapse_shape %arg0 [[0, 1]] : memref<64x64xi32> into memref<4096xi32>
  %flat_out = memref.collapse_shape %arg1 [[0, 1]] : memref<64x64xi32> into memref<4096xi32>
  %v = npuvector.transfer_read %flat_in[%c0] [%c86] [%c86], %c0_i32 : memref<4096xi32>, !npuvector<?xi32>
  %one = npuvector.broadcast %c1_i32[%c86] [%c86] : i32 to !npuvector<?xi32>
  %sum = arith.addi %v, %one : !npuvector<?xi32>
  npuvector.transfer_write %sum, %flat_out[%c0] : !npuvector<?xi32>, memref<4096xi32>
  return
}

// -----

// A view that is read in addition to being written keeps its root argument
// an InOut instead of an Out.
func.func @test_store_through_read_view(%arg0 : memref<64x64xi32>, %arg1 : memref<64x64xi32>) {
  // CHECK-LABEL: func.func @test_store_through_read_view(
  // CHECK-SAME: attributes {emitpy.inout_args = array<i64: 1>, emitpy.pypto_kernel}

  %c0 = arith.constant 0 : index
  %c86 = arith.constant 86 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %flat_out = memref.collapse_shape %arg1 [[0, 1]] : memref<64x64xi32> into memref<4096xi32>
  %v = npuvector.transfer_read %flat_out[%c0] [%c86] [%c86], %c0_i32 : memref<4096xi32>, !npuvector<?xi32>
  %one = npuvector.broadcast %c1_i32[%c86] [%c86] : i32 to !npuvector<?xi32>
  %sum = arith.addi %v, %one : !npuvector<?xi32>
  npuvector.transfer_write %sum, %flat_out[%c0] : !npuvector<?xi32>, memref<4096xi32>
  return
}

// -----

func.func @test_collapse_and_dynamic_npuvector(%arg0 : memref<64x64xi32>, %arg1 : memref<64x64xi32>) {
  // CHECK-LABEL: func.func @test_collapse_and_dynamic_npuvector(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.INT32
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.INT32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // A statically shaped collapse view becomes pl.reshape over the source
  // tensor. The replacement keeps the memref result type: the type converter
  // is the identity, so a type-changing replacement would demand a
  // materialization at already-converted users (a live pl.load) and abort
  // the full conversion.
  // CHECK: %[[FLAT0:.*]] = emitpy.call_opaque "pl.reshape"(%arg0) {args = [0 : index, #emitpy.opaque<"{{\[4096\]}}">
  // CHECK-SAME: -> memref<4096xi32>
  // CHECK: %[[FLAT1:.*]] = emitpy.call_opaque "pl.reshape"(%arg1) {args = [0 : index, #emitpy.opaque<"{{\[4096\]}}">
  // CHECK-SAME: -> memref<4096xi32>
  // The tile store needs a 2D memref destination: the flat output view is
  // reshaped again into a [1, 4096] memref.
  // CHECK: emitpy.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} : index {
  // Index arithmetic lowers to scalar pl calls: floordivsi keeps Python
  // floor semantics through its own infix pseudo-callee, and minsi becomes
  // pl.min.
  // CHECK: emitpy.call_opaque "floordivsi"(%{{.+}}, %{{.+}})
  // CHECK: %[[BEG:.*]] = emitpy.call_opaque "pl.min"({{.+}}) : (index, index) -> index
  // CHECK: %{{.+}} = emitpy.call_opaque "pl.min"({{.+}}) : (index, index) -> index
  // CHECK: %[[LEN:.*]] = emitpy.call_opaque "pl.min"({{.+}}) : (index, index) -> index
  // The tile uses the maxSizes bound and carries the runtime valid length.
  // CHECK: %[[V:.*]] = emitpy.call_opaque "pl.load"(%[[FLAT0]], %[[BEG]], %[[LEN]]) {args = [0 : index, {{\[[0-9]+ : index\]}}, #emitpy.opaque<"{{\[86\]}}">, {{\[[0-9]+ : index\]}}
  // CHECK-SAME: -> !emitpy.opaque<"pl.Tile{{\[\[86\], pl\.INT32\]}}">
  // The broadcast scalar feeds the tile add directly.
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.add"(%[[V]], %{{.+}}) : (!emitpy.opaque<"pl.Tile{{\[\[86\], pl\.INT32\]}}">, i32) -> !emitpy.opaque<"pl.Tile{{\[\[86\], pl\.INT32\]}}">
  // The rank-1 result is stored directly through the flat view.
  // CHECK: emitpy.call_opaque "pl.store"(%[[SUM]], {{.*}}, %[[BEG]])

  // The collapse views ride in the pypto layer together with the scalar
  // index arithmetic; the floor division keeps its floordivsi pseudo-callee
  // for Python floor semantics.
  // PYPTO-LABEL: func.func @test_collapse_and_dynamic_npuvector(
  // PYPTO: %[[FLAT0:.*]] = pypto.reshape %arg0 : memref<64x64xi32> to memref<4096xi32>
  // PYPTO: %[[FLAT1:.*]] = pypto.reshape %arg1 : memref<64x64xi32> to memref<4096xi32>
  // PYPTO: %[[BEG:.*]] = pypto.min {{.*}} : index, index to index
  // PYPTO: %[[V:.*]] = pypto.load %[[FLAT0]][%[[BEG]]] padded[{{.*}}] valid[{{.*}}] : memref<4096xi32> -> !pypto.tile<i32, [86]>

  %c-1 = arith.constant -1 : index
  %c4096 = arith.constant 4096 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c48 = arith.constant 48 : index
  %c86 = arith.constant 86 : index
  %c-4128 = arith.constant -4128 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %flat0 = memref.collapse_shape %arg0 [[0, 1]] : memref<64x64xi32> into memref<4096xi32>
  %flat1 = memref.collapse_shape %arg1 [[0, 1]] : memref<64x64xi32> into memref<4096xi32>
  scf.for %i = %c0 to %c48 step %c1 {
    %row = arith.muli %i, %c86 : index
    %blk = arith.floordivsi %i, %c48 : index
    %pad = arith.muli %blk, %c-4128 : index
    %beg0 = arith.addi %row, %pad : index
    %beg = arith.minsi %beg0, %c4096 : index
    %end0 = arith.addi %beg, %c86 : index
    %end = arith.minsi %end0, %c4096 : index
    %neg = arith.muli %beg, %c-1 : index
    %len0 = arith.addi %end, %neg : index
    %len = arith.minsi %len0, %c86 : index
    %v = npuvector.transfer_read %flat0[%beg] [%len] [%c86], %c0_i32 : memref<4096xi32>, !npuvector<?xi32>
    %b = npuvector.broadcast %c1_i32[%len] [%c86] : i32 to !npuvector<?xi32>
    %sum = arith.addi %v, %b : !npuvector<?xi32>
    npuvector.transfer_write %sum, %flat1[%beg] : !npuvector<?xi32>, memref<4096xi32>
  }
  return
}

// -----

func.func @test_expand_shape(%arg0 : memref<4096xf32>, %arg1 : memref<64x64xf32>) {
  // CHECK-LABEL: func.func @test_expand_shape(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // A statically shaped expand view becomes pl.reshape over the source
  // tensor, mirroring the collapse handling; the replacement keeps the
  // memref result type so no materialization is needed at users.
  // CHECK: %[[VIEW:.*]] = emitpy.call_opaque "pl.reshape"(%arg0) {args = [0 : index, #emitpy.opaque<"{{\[64, 64\]}}">
  // CHECK-SAME: -> memref<64x64xf32>
  // CHECK: %[[V:.*]] = emitpy.call_opaque "pl.load"(%[[VIEW]])
  // CHECK: emitpy.call_opaque "pl.store"(%[[V]], %arg1)

  // The expand view rides in the pypto layer; its memref result type feeds
  // the pypto.load directly.
  // PYPTO-LABEL: func.func @test_expand_shape(
  // PYPTO: %[[VIEW:.*]] = pypto.reshape %arg0 : memref<4096xf32> to memref<64x64xf32>
  // PYPTO: %[[V:.*]] = pypto.load %[[VIEW]][{{.*}}] : memref<64x64xf32> -> !pypto.tile<f32, [32, 32]>

  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %view = memref.expand_shape %arg0 [[0, 1]] output_shape [64, 64] : memref<4096xf32> into memref<64x64xf32>
  %v = vector.transfer_read %view[%c0, %c0], %cst : memref<64x64xf32>, vector<32x32xf32>
  vector.transfer_write %v, %arg1[%c0, %c0] : vector<32x32xf32>, memref<64x64xf32>
  return
}

// -----

func.func @test_memref_shape_views(%arg0 : memref<64x32xf32>, %arg1 : memref<32x64xf32>, %arg2 : memref<16x16xf32>, %shape : memref<2xindex>) {
  // CHECK-LABEL: func.func @test_memref_shape_views(
  // CHECK: %[[T:.*]] = emitpy.call_opaque "pl.transpose"(%arg0)
  // CHECK: %[[R:.*]] = emitpy.call_opaque "pl.reshape"(%arg1)
  // The subview folds into its load: the memory op addresses the reshape's
  // result directly, with the window offsets on its own offsets.
  // CHECK: %[[V:.*]] = emitpy.call_opaque "pl.load"(%[[R]])
  // CHECK: emitpy.call_opaque "pl.store"

  // The transpose and reshape ride in the pypto layer; the subview folds
  // into the load, which addresses the reshape result directly.
  // PYPTO-LABEL: func.func @test_memref_shape_views(
  // PYPTO: %[[T:.*]] = pypto.transpose %arg0, 0, 1 : memref<64x32xf32> to memref<32x64xf32, #map>
  // PYPTO: %[[R:.*]] = pypto.reshape %arg1 : memref<32x64xf32> to memref<16x128xf32>
  // PYPTO: %[[V:.*]] = pypto.load %[[R]][{{.*}}] : memref<16x128xf32> -> !pypto.tile<f32, [16, 16]>

  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %t = memref.transpose %arg0 (d0, d1) -> (d1, d0) : memref<64x32xf32> to memref<32x64xf32, affine_map<(d0, d1) -> (d0 + d1 * 32)>>
  %vt = vector.transfer_read %t[%c0, %c0], %cst : memref<32x64xf32, affine_map<(d0, d1) -> (d0 + d1 * 32)>>, vector<16x16xf32>
  vector.transfer_write %vt, %arg1[%c0, %c0] : vector<16x16xf32>, memref<32x64xf32>
  %r = memref.reshape %arg1(%shape) : (memref<32x64xf32>, memref<2xindex>) -> memref<16x128xf32>
  %s = memref.subview %r[0, 0] [16, 16] [1, 1] : memref<16x128xf32> to memref<16x16xf32, strided<[128, 1]>>
  %v = vector.transfer_read %s[%c0, %c0], %cst : memref<16x16xf32, strided<[128, 1]>>, vector<16x16xf32>
  vector.transfer_write %v, %arg2[%c0, %c0] : vector<16x16xf32>, memref<16x16xf32>
  return
}

// -----

func.func @test_memref_reinterpret_cast(%arg0 : memref<64xf32>, %arg1 : memref<16xf32>) {
  // CHECK-LABEL: func.func @test_memref_reinterpret_cast(
  // The reinterpret_cast folds into its load: the window offset lands on
  // the memory op's offsets, addressing the base directly.
  // CHECK: %[[V:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK-SAME: #emitpy.opaque<"{{\[16\]}}">
  // CHECK: emitpy.call_opaque "pl.store"

  // A reinterpret_cast with a static offset folds into the load.
  // PYPTO-LABEL: func.func @test_memref_reinterpret_cast(
  // PYPTO: %[[V:.*]] = pypto.load %arg0[{{.*}}] : memref<64xf32> -> !pypto.tile<f32, [16]>

  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %r = memref.reinterpret_cast %arg0 to offset: [16], sizes: [16], strides: [1] : memref<64xf32> to memref<16xf32, strided<[1], offset: 16>>
  %v = vector.transfer_read %r[%c0], %cst : memref<16xf32, strided<[1], offset: 16>>, vector<16xf32>
  vector.transfer_write %v, %arg1[%c0] : vector<16xf32>, memref<16xf32>
  return
}

// -----

func.func @test_scalar_select(%arg0 : memref<1024x1024xf32>, %arg1 : memref<1024x1024xf32>) {
  // CHECK-LABEL: func.func @test_scalar_select(
  // CHECK-SAME: %arg1: !emitpy.opaque<"pl.Tensor{{[^"]*}}pl.FP32
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // CHECK: emitpy.spmd_scope (%{{.+}}) in (64) {
  // Scalar index math stays arith in the first stage (pypto is a tile
  // dialect); the second stage maps it onto infix pseudo-callees named
  // after the arith ops (printed by the translator as plain Python
  // expressions and the conditional-expression form of select).
  // CHECK: %[[MUL:.*]] = emitpy.call_opaque "muli"({{.+}}) : (index, index) -> index
  // CHECK: %[[CMP:.*]] = emitpy.call_opaque "lt"({{.+}}) : (index, index) -> i1
  // CHECK: %[[SEL:.*]] = emitpy.call_opaque "select"(%[[CMP]], %[[MUL]], %{{.+}}) : (i1, index, index) -> index
  // CHECK: emitpy.call_opaque "pl.load"(%arg0, %[[SEL]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, #emitpy.opaque<"{{\[8, 1024\]}}">
  // CHECK: emitpy.call_opaque "pl.store"(%{{.+}}, %arg1, %[[SEL]], %{{.+}}) {args = [0 : index, {{\[[0-9]+ : index, [0-9]+ : index\]}}, 1 : index]

  // Scalar arithmetic keeps the arith op through the first stage; only
  // the tile work rides in the pypto layer.
  // PYPTO-LABEL: func.func @test_scalar_select(
  // PYPTO: %[[MUL:.*]] = arith.muli %{{.+}}, %{{.+}} : index
  // PYPTO: %[[CMP:.*]] = arith.cmpi slt, %{{.+}}, %{{.+}} : index
  // PYPTO: %[[SEL:.*]] = arith.select %[[CMP]], %[[MUL]], %{{.+}} : index

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  %cf0 = arith.constant 0.0 : f32
  scf.parallel (%blk) = (%c0) to (%c64) step (%c1) {
    %row0 = arith.muli %blk, %c2 : index
    scf.for %t = %c0 to %c2 step %c1 {
      %cmp = arith.cmpi slt, %t, %c2 : index
      %row = arith.select %cmp, %row0, %c0 : index
      %v = vector.transfer_read %arg0[%row, %c0], %cf0 : memref<1024x1024xf32>, vector<8x1024xf32>
      vector.transfer_write %v, %arg1[%row, %c0] : vector<8x1024xf32>, memref<1024x1024xf32>
    }
  }
  return
}

// -----

// Column broadcasts precede the loop-local load and fuse into expand
// operations once the mapped data Tile is available.

func.func @test_col_broadcast_fusion_static(%arg0 : memref<8x32xf32>, %arg1 : memref<32xf32>, %arg2 : memref<8x32xf32>, %arg3 : memref<32xf32>) {
  // CHECK-LABEL: func.func @test_col_broadcast_fusion_static(
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "pl.load"(%arg1)
  // CHECK: %[[BIAS:.*]] = emitpy.call_opaque "pl.load"(%arg3)
  // CHECK-NOT: "pl.tile.full"
  // CHECK: emitpy.for
  // CHECK: %[[TILE:.*]] = emitpy.call_opaque "pl.load"(%arg0,
  // CHECK: %[[VEC:.*]] = emitpy.call_opaque "pl.reshape"(%[[ROW]])
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.col_expand_add"(%[[TILE]], %[[VEC]])
  // CHECK: %[[COL:.*]] = emitpy.call_opaque "pl.reshape"(%[[BIAS]])
  // CHECK: %[[PRODUCT:.*]] = emitpy.call_opaque "pl.col_expand_mul"(%[[SUM]], %[[COL]])
  // CHECK-NOT: "pl.tile.full"
  // CHECK: emitpy.call_opaque "pl.store"(%[[PRODUCT]], %arg2,

  // PYPTO-LABEL: func.func @test_col_broadcast_fusion_static(
  // PYPTO: %[[ROW:.*]] = pypto.load %arg1[{{.*}}] : memref<32xf32> -> !pypto.tile<f32, [32]>
  // PYPTO: %[[BIAS:.*]] = pypto.load %arg3[{{.*}}] : memref<32xf32> -> !pypto.tile<f32, [32]>
  // PYPTO: pypto.range
  // PYPTO: %[[TILE:.*]] = pypto.load %arg0[{{.*}}] : memref<8x32xf32> -> !pypto.tile<f32, [8, 32]>
  // PYPTO: %[[VEC:.*]] = pypto.reshape %[[ROW]] {{.*}} to !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[SUM:.*]] = pypto.col_expand_add %[[TILE]], %[[VEC]] : !pypto.tile<f32, [8, 32]>, !pypto.tile<f32, [1, 32]> to !pypto.tile<f32, [8, 32]>
  // PYPTO: %[[COL:.*]] = pypto.reshape %[[BIAS]] {{.*}} to !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[PRODUCT:.*]] = pypto.col_expand_mul %[[SUM]], %[[COL]] : !pypto.tile<f32, [8, 32]>, !pypto.tile<f32, [1, 32]> to !pypto.tile<f32, [8, 32]>
  // PYPTO: pypto.store %[[PRODUCT]], %arg2[{{.*}}]

  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 0.0 : f32
  %row = npuvector.transfer_read %arg1[%c0], %cst : memref<32xf32>, !npuvector<32xf32>
  %bcast = npuvector.broadcast %row : !npuvector<32xf32> to !npuvector<8x32xf32> {dimension = array<i64: 1>}
  %bias = npuvector.transfer_read %arg3[%c0], %cst : memref<32xf32>, !npuvector<32xf32>
  %row_bcast = npuvector.broadcast %bias : !npuvector<32xf32> to !npuvector<8x32xf32> {dimension = array<i64: 1>}
  scf.for %i = %c0 to %c8 step %c8 {
    %tile = npuvector.transfer_read %arg0[%i, %c0], %cst : memref<8x32xf32>, !npuvector<8x32xf32>
    %sum = arith.addf %bcast, %tile : !npuvector<8x32xf32>
    %product = arith.mulf %sum, %row_bcast : !npuvector<8x32xf32>
    npuvector.transfer_write %product, %arg2[%i, %c0] : !npuvector<8x32xf32>, memref<8x32xf32>
  }
  return
}

// -----

// Dynamic-rows variant: the broadcast carries per-dimension runtime sizes
// and max bounds; the subf keeps the broadcast on its rhs (no operand swap
// for non-commutative ops).

func.func @test_col_broadcast_fusion_dynamic(%arg0 : memref<8x32xf32>, %arg1 : memref<32xf32>, %arg2 : memref<8x32xf32>) {
  // CHECK-LABEL: func.func @test_col_broadcast_fusion_dynamic(
  // CHECK: %[[VEC:.*]] = emitpy.call_opaque "pl.reshape"({{.*}})
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.col_expand_sub"({{.*}}, %[[VEC]])
  // CHECK: emitpy.call_opaque "pl.store"(%[[SUM]], %arg2)

  // PYPTO-LABEL: func.func @test_col_broadcast_fusion_dynamic(
  // PYPTO: %[[VEC:.*]] = pypto.reshape {{.*}} extents[%c1, %c32_0] : !pypto.tile<f32, [32]> to !pypto.tile<f32, [1, 32]>
  // PYPTO: %[[SUM:.*]] = pypto.col_expand_sub {{.*}}, %[[VEC]] : !pypto.tile<f32, [8, 32]>, !pypto.tile<f32, [1, 32]> to !pypto.tile<f32, [8, 32]>
  // PYPTO: pypto.store %[[SUM]], %arg2[{{.*}}] : !pypto.tile<f32, [8, 32]>, memref<8x32xf32>

  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.0 : f32
  %tile = npuvector.transfer_read %arg0[%c0, %c0] [%c8, %c32] [%c8, %c32], %cst : memref<8x32xf32>, !npuvector<?x32xf32>
  %row = npuvector.transfer_read %arg1[%c0] [%c32] [%c32], %cst : memref<32xf32>, !npuvector<32xf32>
  %bcast = npuvector.broadcast %row[%c8, %c32] [%c8, %c32] : !npuvector<32xf32> to !npuvector<?x32xf32> {dimension = array<i64: 1>}
  %diff = arith.subf %tile, %bcast : !npuvector<?x32xf32>
  npuvector.transfer_write %diff, %arg2[%c0, %c0] : !npuvector<?x32xf32>, memref<8x32xf32>
  return
}

// -----

// Scalar arithmetic and floor preserve width 6. Transpose exchanges the matrix axes.
func.func @test_padded_operations(%arg0 : memref<1x6xf32>, %arg1 : memref<1xf32>, %arg2 : memref<1x6xf32>, %arg3 : memref<8x6xf32>, %arg4 : memref<6x8xf32>) {
  // PYPTO-LABEL: func.func @test_padded_operations(
  // PYPTO: %[[LOAD:.*]] = pypto.load %arg0[{{.*}}] : memref<1x6xf32> -> !pypto.tile<f32, [1, 6]>
  // PYPTO: %[[FLAT:.*]] = pypto.reshape %[[LOAD]] : !pypto.tile<f32, [1, 6]> to !pypto.tile<f32, [6]>
  // PYPTO: %[[DIV:.*]] = pypto.div %[[FLAT]], {{.*}} to !pypto.tile<f32, [6]>
  // PYPTO: %[[MUL:.*]] = pypto.mul %[[DIV]], {{.*}} to !pypto.tile<f32, [6]>
  // PYPTO: %[[INT:.*]] = pypto.cast %[[MUL]] {{.*}} : !pypto.tile<f32, [6]> to !pypto.tile<i32, [6]>
  // PYPTO: %[[FLOOR:.*]] = pypto.cast %[[INT]] : !pypto.tile<i32, [6]> to !pypto.tile<f32, [6]>
  // PYPTO: pypto.store %[[FLOOR]], %arg2[{{.*}}]
  // PYPTO: %[[MATRIX:.*]] = pypto.load %arg3[{{.*}}] : memref<8x6xf32> -> !pypto.tile<f32, [8, 6]>
  // PYPTO: %[[T:.*]] = pypto.transpose %[[MATRIX]], 0, 1 : !pypto.tile<f32, [8, 6]> to !pypto.tile<f32, [6, 8]>
  // PYPTO: pypto.store %[[T]], %arg4[{{.*}}] : !pypto.tile<f32, [6, 8]>, memref<6x8xf32>
  // CHECK-LABEL: func.func @test_padded_operations(
  // CHECK: %[[INT:.*]] = emitpy.call_opaque "pl.cast"{{.*}} -> !emitpy.opaque<"pl.Tile{{\[\[6\], pl\.INT32\]}}">
  // CHECK: emitpy.call_opaque "pl.cast"(%[[INT]]) {{.*}} -> !emitpy.opaque<"pl.Tile{{\[\[6\], pl\.FP32\]}}">
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, %arg2)
  // CHECK: %[[T:.*]] = emitpy.call_opaque "pl.transpose"{{.*}} -> !emitpy.opaque<"pl.Tile{{\[\[6, 8\], pl\.FP32\]}}">
  // CHECK: emitpy.call_opaque "pl.store"(%[[T]], %arg4)

  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c6 = arith.constant 6 : index
  %zero = arith.constant 0.0 : f32
  %factor = arith.constant 1.5 : f32
  %den = npuvector.transfer_read %arg1[%c0], %zero : memref<1xf32>, !npuvector.f32
  %den_tile = npuvector.broadcast %den[%c6] [%c6] : !npuvector.f32 to !npuvector<6xf32>
  %factor_tile = npuvector.broadcast %factor[%c6] [%c6] : f32 to !npuvector<6xf32>
  %tile = npuvector.transfer_read %arg0[%c0, %c0] [%c6] [%c6], %zero : memref<1x6xf32>, !npuvector<6xf32>
  %ratio = arith.divf %tile, %den_tile : !npuvector<6xf32>
  %weighted = arith.mulf %ratio, %factor_tile : !npuvector<6xf32>
  %floored = math.floor %weighted : !npuvector<6xf32>
  npuvector.transfer_write %floored, %arg2[%c0, %c0] : !npuvector<6xf32>, memref<1x6xf32>
  %matrix = npuvector.transfer_read %arg3[%c0, %c0] [%c8, %c6] [%c8, %c6], %zero : memref<8x6xf32>, !npuvector<8x6xf32>
  %transposed = npuvector.transpose %matrix, [1, 0] : !npuvector<8x6xf32> to !npuvector<6x8xf32>
  npuvector.transfer_write %transposed, %arg4[%c0, %c0] : !npuvector<6x8xf32>, memref<6x8xf32>
  return
}

// -----

// Check scalar selection and a column-broadcast mask.
func.func @test_mapped_cmp_select(%arg0 : memref<10xi64>, %arg1 : memref<10xi8>, %arg2 : memref<10xi64>, %arg3 : memref<32xf32>, %arg4 : memref<2x32xf32>, %arg5 : memref<2x32xf32>) {
  // PYPTO-LABEL: func.func @test_mapped_cmp_select(
  // PYPTO: %[[DIFF:.*]] = pypto.sub {{.*}} to !pypto.tile<i32, [10]>
  // PYPTO: %[[MASK:.*]] = pypto.cmp ge, %[[DIFF]], {{.*}} -> !pypto.tile<i1, [10]>
  // PYPTO: %[[SELECTED:.*]] = pypto.select %[[MASK]], %[[DIFF]], {{.*}} : !pypto.tile<i1, [10]>, !pypto.tile<i32, [10]>, i32 to !pypto.tile<i32, [10]>
  // PYPTO: %[[WIDE:.*]] = pypto.cast %[[SELECTED]] : !pypto.tile<i32, [10]> to !pypto.tile<i64, [10]>
  // PYPTO: %[[DATA:.*]] = pypto.load %arg4[{{.*}}] : memref<2x32xf32> -> !pypto.tile<f32, [2, 32]>
  // PYPTO: %[[CARRIER:.*]] = pypto.tile_full "0.0" : !pypto.tile<f32, [2, 32]>
  // PYPTO: %[[EXPANDED:.*]] = pypto.col_expand %[[CARRIER]], {{.*}} to !pypto.tile<f32, [2, 32]>
  // PYPTO: %[[LIFTED:.*]] = pypto.reshape %[[EXPANDED]]{{.*}} valid[{{.*}}] : !pypto.tile<f32, [2, 32]> to !pypto.tile<f32, [2, 32]>
  // PYPTO: %[[COLUMN_MASK:.*]] = pypto.cmp {{ *}}eq, %[[LIFTED]], {{.*}} -> !pypto.tile<i1, [2, 32]>
  // PYPTO: %[[LANES:.*]] = pypto.select %[[COLUMN_MASK]],
  // PYPTO: %[[INV:.*]] = pypto.cmp eq, %[[LANES]],
  // PYPTO: %[[COLUMN_SELECT:.*]] = pypto.select %[[INV]], %[[DATA]], {{.*}} : !pypto.tile<i1, [2, 32]>, !pypto.tile<f32, [2, 32]>, f32 to !pypto.tile<f32, [2, 32]>
  // PYPTO: pypto.store %[[COLUMN_SELECT]], %arg5[{{.*}}]
  // CHECK-LABEL: func.func @test_mapped_cmp_select(
  // CHECK: emitpy.call_opaque "pl.cast"{{.*}} -> !emitpy.opaque<"pl.Tile{{\[\[10\], pl\.INT64\]}}">
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, %arg2)
  // CHECK: emitpy.call_opaque "pl.col_expand"({{.*}}, {{.*}}) -> !emitpy.opaque<"pl.Tile{{\[\[2, 32\], pl\.FP32\]}}">
  // CHECK-NOT: "pl.col_expand_add"
  // CHECK: %[[COLUMN_SELECT:.*]] = emitpy.call_opaque "pl.tile.select"{{.*}} -> !emitpy.opaque<"pl.Tile{{\[\[2, 32\], pl\.FP32\]}}">
  // CHECK: emitpy.call_opaque "pl.store"(%[[COLUMN_SELECT]], %arg5)

  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c10 = arith.constant 10 : index
  %c32 = arith.constant 32 : index
  %zero_i64 = arith.constant 0 : i64
  %zero_i32 = arith.constant 0 : i32
  %one_i32 = arith.constant 1 : i32
  %zero_f32 = arith.constant 0.0 : f32
  %input = npuvector.transfer_read %arg0[%c0] [%c10] [%c10], %zero_i64 : memref<10xi64>, !npuvector<10xi64>
  %narrow = npuvector.trunci %input : !npuvector<10xi64> to !npuvector<10xi32>
  %zero = npuvector.broadcast %zero_i32[%c10] [%c10] : i32 to !npuvector<10xi32>
  %one = npuvector.broadcast %one_i32[%c10] [%c10] : i32 to !npuvector<10xi32>
  %negative = npuvector.cmpi slt, %narrow, %zero : !npuvector<10xi32> to !npuvector<10xi1>
  %float = npuvector.uitofp %negative : !npuvector<10xi1> to !npuvector<10xf16>
  %byte = npuvector.fptoui %float : !npuvector<10xf16> to !npuvector<10xi8>
  npuvector.transfer_write %byte, %arg1[%c0] : !npuvector<10xi8>, memref<10xi8>
  %diff = arith.subi %narrow, %one : !npuvector<10xi32>
  %below = npuvector.cmpi slt, %diff, %zero : !npuvector<10xi32> to !npuvector<10xi1>
  %clamped = npuvector.select %below, %zero, %diff : !npuvector<10xi1>, !npuvector<10xi32>
  %wide = npuvector.extsi %clamped : !npuvector<10xi32> to !npuvector<10xi64>
  npuvector.transfer_write %wide, %arg2[%c0] : !npuvector<10xi64>, memref<10xi64>
  %bias = npuvector.transfer_read %arg3[%c0] [%c32] [%c32], %zero_f32 : memref<32xf32>, !npuvector<32xf32>
  %zero_rows = npuvector.broadcast %zero_f32[%c32] [%c32] : f32 to !npuvector<32xf32>
  %condition = npuvector.cmpf oeq, %bias, %zero_rows : !npuvector<32xf32> to !npuvector<32xi1>
  %data = npuvector.transfer_read %arg4[%c0, %c0] [%c2, %c32] [%c2, %c32], %zero_f32 : memref<2x32xf32>, !npuvector<2x32xf32>
  %row_mask = npuvector.broadcast %condition[%c2, %c32] [%c2, %c32] : !npuvector<32xi1> to !npuvector<2x32xi1> {dimension = array<i64: 1>}
  %zero_data = npuvector.broadcast %zero_f32[%c2, %c32] [%c2, %c32] : f32 to !npuvector<2x32xf32>
  %selected = npuvector.select %row_mask, %zero_data, %data : !npuvector<2x32xi1>, !npuvector<2x32xf32>
  npuvector.transfer_write %selected, %arg5[%c0, %c0] : !npuvector<2x32xf32>, memref<2x32xf32>
  return
}

// -----

// Mask unpacking preserves the broadcast shape and the legacy vector type.
func.func @test_padded_cmp_narrow_cast(%arg0 : memref<1x6xf32>, %arg1 : memref<1x6xi32>, %arg2 : memref<2x6xi8>, %arg3 : memref<2x8xf32>, %arg4 : memref<2x8xi8>) {
  // PYPTO-LABEL: func.func @test_padded_cmp_narrow_cast(
  // PYPTO: %[[LOAD:.*]] = pypto.load %arg0[{{.*}}] : memref<1x6xf32> -> !pypto.tile<f32, [1, 6]>
  // PYPTO: %[[INT:.*]] = pypto.select {{.*}} to !pypto.tile<i32, [6]>
  // The extension to i32 folds into the unpacking select.
  // PYPTO: pypto.store %[[INT]], %arg1[{{.*}}]
  // PYPTO: %[[MASK:.*]] = pypto.cmp lt, {{.*}} -> !pypto.tile<i1, [2, 6]>
  // PYPTO: %[[ONE:.*]] = pypto.tile_full "1" : !pypto.tile<i32, [2, 6]>
  // PYPTO: %[[ZERO:.*]] = pypto.tile_full "0" : !pypto.tile<i32, [2, 6]>
  // PYPTO: %[[UNPACK:.*]] = pypto.select %[[MASK]], %[[ONE]], %[[ZERO]] : !pypto.tile<i1, [2, 6]>, !pypto.tile<i32, [2, 6]>, !pypto.tile<i32, [2, 6]> to !pypto.tile<i32, [2, 6]>
  // PYPTO: %[[HALF:.*]] = pypto.cast %[[UNPACK]] : !pypto.tile<i32, [2, 6]> to !pypto.tile<f16, [2, 6]>
  // PYPTO: %[[BYTE:.*]] = pypto.cast %[[HALF]] {saturation_mode = "off"} : !pypto.tile<f16, [2, 6]> to !pypto.tile<i8, [2, 6]>
  // PYPTO: pypto.store %[[BYTE]], %arg2[{{.*}}]
  // PYPTO: %[[LEGACY_ONE:.*]] = pypto.tile_full "1" : vector<2x8xi32>
  // PYPTO: %[[LEGACY_ZERO:.*]] = pypto.tile_full "0" : vector<2x8xi32>
  // PYPTO: pypto.select {{.*}}, %[[LEGACY_ONE]], %[[LEGACY_ZERO]] : vector<2x8xi1>, vector<2x8xi32>, vector<2x8xi32> to vector<2x8xi32>
  // CHECK-LABEL: func.func @test_padded_cmp_narrow_cast(
  // CHECK: emitpy.call_opaque "pl.tile.select"{{.*}} -> !emitpy.opaque<"pl.Tile{{\[\[2, 6\], pl\.INT32\]}}">
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, %arg2)
  // CHECK: emitpy.call_opaque "pl.tile.full"() {args = [#emitpy.opaque<"[2, 8]">, #emitpy.opaque<"pl.INT32">, #emitpy.opaque<"pl.const(1, pl.INT32)">]
  // CHECK: emitpy.call_opaque "pl.tile.full"() {args = [#emitpy.opaque<"[2, 8]">, #emitpy.opaque<"pl.INT32">, #emitpy.opaque<"pl.const(0, pl.INT32)">]
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, %arg4)

  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c6 = arith.constant 6 : index
  %zero = arith.constant 0.0 : f32
  %value = npuvector.transfer_read %arg0[%c0, %c0] [%c6] [%c6], %zero : memref<1x6xf32>, !npuvector<6xf32>
  %broadcast = npuvector.broadcast %zero[%c6] [%c6] : f32 to !npuvector<6xf32>
  %cmp = npuvector.cmpf olt, %value, %broadcast : !npuvector<6xf32> to !npuvector<6xi1>
  %int = npuvector.extui %cmp : !npuvector<6xi1> to !npuvector<6xi32>
  npuvector.transfer_write %int, %arg1[%c0, %c0] : !npuvector<6xi32>, memref<1x6xi32>
  %expanded = npuvector.broadcast %cmp[%c2, %c6] [%c2, %c6] : !npuvector<6xi1> to !npuvector<2x6xi1> {dimension = array<i64: 1>}
  %float = npuvector.uitofp %expanded : !npuvector<2x6xi1> to !npuvector<2x6xf16>
  %byte = npuvector.fptoui %float : !npuvector<2x6xf16> to !npuvector<2x6xi8>
  npuvector.transfer_write %byte, %arg2[%c0, %c0] : !npuvector<2x6xi8>, memref<2x6xi8>
  %legacy_value = vector.transfer_read %arg3[%c0, %c0], %zero : memref<2x8xf32>, vector<2x8xf32>
  %legacy_broadcast = vector.broadcast %zero : f32 to vector<2x8xf32>
  %legacy_cmp = arith.cmpf olt, %legacy_value, %legacy_broadcast : vector<2x8xf32>
  %legacy_float = arith.uitofp %legacy_cmp : vector<2x8xi1> to vector<2x8xf16>
  %legacy_byte = arith.fptoui %legacy_float : vector<2x8xf16> to vector<2x8xi8>
  vector.transfer_write %legacy_byte, %arg4[%c0, %c0] : vector<2x8xi8>, memref<2x8xi8>
  return
}

// -----

// Lower a singleton masked fill to singleton tile operations.
func.func @scalar_bf16_masked_fill(%mask : memref<32xi8>, %input : memref<32xbf16>, %output : memref<32xbf16>, %offset : index) {
  // PYPTO-LABEL: func.func @scalar_bf16_masked_fill(
  // PYPTO: pypto.spmd (%{{.*}}) in (1) {
  // PYPTO-NEXT: %[[MASK:.*]] = pypto.load %arg0[%arg3] : memref<32xi8> -> !pypto.tile<i8, [1]>
  // PYPTO-NEXT: %[[INPUT:.*]] = pypto.load %arg1[%arg3] : memref<32xbf16> -> !pypto.tile<bf16, [1]>
  // PYPTO-NEXT: %[[WIDE:.*]] = pypto.cast %[[INPUT]] : !pypto.tile<bf16, [1]> to !pypto.tile<f32, [1]>
  // PYPTO: %[[COND:.*]] = pypto.cmp eq, %[[MASK]], {{.*}} -> !pypto.tile<i1, [1]>
  // PYPTO: %[[SELECTED:.*]] = pypto.select %[[COND]], %[[WIDE]], %{{.*}} :
  // PYPTO: %[[RESULT:.*]] = pypto.cast %[[SELECTED]] : !pypto.tile<f32, [1]> to !pypto.tile<bf16, [1]>
  // PYPTO: pypto.store %[[RESULT]], %arg2[{{.*}}]

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero_i8 = arith.constant 0 : i8
  %zero_bf16 = arith.constant 0.0 : bf16
  %fill_f32 = arith.constant 2.0 : f32
  scf.parallel (%block) = (%c0) to (%c1) step (%c1) {
    %mask_value = npuvector.transfer_read %mask[%offset] [%c1] [%c1], %zero_i8 : memref<32xi8>, !npuvector<1xi8>
    %input_value = npuvector.transfer_read %input[%offset] [%c1] [%c1], %zero_bf16 : memref<32xbf16>, !npuvector<1xbf16>
    %wide = npuvector.extf %input_value : !npuvector<1xbf16> to !npuvector<1xf32>
    %zero = npuvector.broadcast %zero_i8[%c1] [%c1] : i8 to !npuvector<1xi8>
    %condition = npuvector.cmpi ne, %mask_value, %zero : !npuvector<1xi8> to !npuvector<1xi1>
    %fill = npuvector.broadcast %fill_f32[%c1] [%c1] : f32 to !npuvector<1xf32>
    %selected = npuvector.select %condition, %fill, %wide : !npuvector<1xi1>, !npuvector<1xf32>
    %result = npuvector.truncf %selected : !npuvector<1xf32> to !npuvector<1xbf16>
    npuvector.transfer_write %result, %output[%offset] : !npuvector<1xbf16>, memref<32xbf16>
  }
  return
}

// -----

// A partial final BF16 block must not read beyond the logical row.
func.func @scalar_bf16_wide_row(%input : memref<1x1000xbf16>, %output : memref<1x1000xf32>, %offset : index) {
  // PYPTO-LABEL: func.func @scalar_bf16_wide_row(
  // PYPTO: pypto.spmd (%{{.*}}) in (1) {
  // PYPTO-NEXT: %[[BLOCK:.*]] = pypto.load %arg0[%c0, %arg2] : memref<1x1000xbf16> -> !pypto.tile<bf16, [1, 1]>
  // PYPTO-NEXT: %[[FP32:.*]] = pypto.cast %[[BLOCK]] : !pypto.tile<bf16, [1, 1]> to !pypto.tile<f32, [1, 1]>
  // PYPTO-NEXT: pypto.store %[[FP32]], %arg1[%c0, %arg2] : !pypto.tile<f32, [1, 1]>, memref<1x1000xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : bf16
  scf.parallel (%block) = (%c0) to (%c1) step (%c1) {
    %value = npuvector.transfer_read %input[%c0, %offset] [%c1, %c1] [%c1, %c1], %zero : memref<1x1000xbf16>, !npuvector<1x1xbf16>
    %wide = npuvector.extf %value : !npuvector<1x1xbf16> to !npuvector<1x1xf32>
    npuvector.transfer_write %wide, %output[%c0, %offset] : !npuvector<1x1xf32>, memref<1x1000xf32>
  }
  return
}

// -----

// Full and reduction scratch tiles keep the logical input shape.
func.func @test_tile_allocation_padding(%input : !npuvector<512x2xf32>, %full_output : memref<512x8xf32>, %output : memref<512xf32>) {
  // PYPTO-LABEL: func.func @test_tile_allocation_padding(
  // PYPTO-NOT: pypto.slice
  // PYPTO: %[[FULL:.*]] = pypto.tile_full "0.0"{{.*}} : !pypto.tile<f32, [512, 2]>
  // PYPTO-NOT: pypto.slice
  // PYPTO: %[[SCRATCH:.*]] = pypto.create_tile : <f32, [512, 2]>
  // PYPTO-NOT: pypto.slice
  // PYPTO: pypto.reduction {{ *}}sum, {{ *}}row, %arg0, %[[SCRATCH]] : !pypto.tile<f32, [512, 2]>, !pypto.tile<f32, [512, 2]> -> !pypto.tile<f32, [512]>
  // PYPTO-NOT: pypto.slice
  // PYPTO: return

  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c512 = arith.constant 512 : index
  %zero = arith.constant 0.0 : f32
  %full = npuvector.broadcast %zero[%c512, %c2] [%c512, %c2] : f32 to !npuvector<512x2xf32>
  npuvector.transfer_write %full, %full_output[%c0, %c0] : !npuvector<512x2xf32>, memref<512x8xf32>
  %reduced = npuvector.reduction <add>, %input {reduction_dims = array<i64: 1>} : !npuvector<512x2xf32> into !npuvector<512xf32>
  npuvector.transfer_write %reduced, %output[%c0] : !npuvector<512xf32>, memref<512xf32>
  return
}

// -----

// Each block keeps the scalar workspace in a local tile.
func.func @test_spmd_rank0_workspace(%arg0 : memref<32xf32>, %arg1 : memref<32xf32>) {
  // CHECK-LABEL: func.func @test_spmd_rank0_workspace(
  // CHECK-SAME: %arg0: !emitpy.opaque<"pl.Tensor{{.*FP32.*}}">, %arg1: !emitpy.opaque<"pl.Tensor{{.*FP32.*}}">
  // The private allocation is not promoted to a kernel argument.
  // CHECK-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // CHECK: emitpy.spmd_scope (%[[BLK:.*]]) in (32) {
  // CHECK: emitpy.call_opaque "pl.create_tile"
  // CHECK: emitpy.call_opaque "pl.tile.full"
  // CHECK: %[[INPUT:.*]] = emitpy.call_opaque "pl.load"(%arg0, %[[BLK]])
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.add"(%[[INPUT]], %{{.*}})
  // CHECK: %[[ROW:.*]] = emitpy.call_opaque "pl.reshape"(%[[SUM]])
  // CHECK: emitpy.call_opaque "pl.store"(%{{.*}}, %{{.*}}

  // PYPTO-LABEL: func.func @test_spmd_rank0_workspace(
  // PYPTO-SAME: %arg0: memref<32xf32>, %arg1: memref<32xf32>
  // PYPTO-SAME: attributes {emitpy.out_args = array<i64: 1>, emitpy.pypto_kernel}
  // PYPTO: pypto.spmd (%[[BLK:.*]]) in (32) {
  // PYPTO: %[[ACC:.*]] = pypto.create_tile : <f32, [1]>
  // PYPTO: pypto.tile_full "0.0" : !pypto.tile<f32, [1]>
  // PYPTO: %[[INPUT:.*]] = pypto.load %arg0[%[[BLK]]]
  // PYPTO: %[[SUM:.*]] = pypto.add %[[INPUT]], %[[ACC]] : {{.*}} to !pypto.tile<f32, [1]>
  // PYPTO: pypto.assign {{.*}}, %[[SUM]] {valid_size = 1 : i64}

  %cf0 = arith.constant 0.0 : f32
  scf.forall (%blk) in (32) {
    %alloc = memref.alloc() : memref<f32>
    %zero = npuvector.broadcast %cf0 : f32 to !npuvector.f32
    npuvector.transfer_write %zero, %alloc[] : !npuvector.f32, memref<f32>
    %v = npuvector.transfer_read %arg0[%blk], %cf0 : memref<32xf32>, !npuvector.f32
    %acc = npuvector.transfer_read %alloc[], %cf0 : memref<f32>, !npuvector.f32
    %sum = arith.addf %v, %acc : !npuvector.f32
    npuvector.transfer_write %sum, %alloc[] : !npuvector.f32, memref<f32>
    %final = npuvector.transfer_read %alloc[], %cf0 : memref<f32>, !npuvector.f32
    npuvector.transfer_write %final, %arg1[%blk] : !npuvector.f32, memref<32xf32>
  } {mapping = [#hivm.block]}
  return
}

// -----

// A tail block compares fewer rows than its window holds and broadcasts the
// mask onto the data columns. The packed mask is not an elementwise tile, so
// the lift cannot expand it onto a BOOL carrier: the comparison is rebuilt at
// the broadcast's geometry over the lifted bytes (through an FP16 carrier on
// A2/A3, cast back to INT8), and the select reads the rebuilt mask.
func.func @test_dynamic_cmp_mask_row_lift(%arg0: memref<2048xi8>, %arg1: memref<2048x512xbf16>, %arg2: memref<2048x512xf32>, %rows: index) {
  // PYPTO-LABEL: func.func @test_dynamic_cmp_mask_row_lift(
  // PYPTO: %[[BYTES:[0-9]+]] = pypto.load {{.*}} -> !pypto.tile<i8, [32]>
  // PYPTO: %[[LANES:[0-9]+]] = pypto.cast %[[BYTES]] : !pypto.tile<i8, [32]> to !pypto.tile<f16, [32]>
  // PYPTO: %[[ROW:[0-9]+]] = pypto.reshape %[[LANES]]{{.*}} : !pypto.tile<f16, [32]> to !pypto.tile<f16, [32, 1]>
  // PYPTO: %[[CARRIER:[0-9]+]] = pypto.tile_full "0.0" extents[{{.*}}] : !pypto.tile<f16, [32, 512]>
  // PYPTO: pypto.reshape %[[CARRIER]]{{.*}} valid[{{.*}}] : !pypto.tile<f16, [32, 512]> to !pypto.tile<f16, [32, 512]>
  // PYPTO: %[[LIFTED:[0-9]+]] = pypto.row_expand {{.*}}, %[[ROW]] : !pypto.tile<f16, [32, 512]>, !pypto.tile<f16, [32, 1]> to !pypto.tile<f16, [32, 512]>
  // PYPTO: %[[NARROW:[0-9]+]] = pypto.cast %[[LIFTED]]{{.*}} : !pypto.tile<f16, [32, 512]> to !pypto.tile<i8, [32, 512]>
  // PYPTO: %[[MASK:[0-9]+]] = pypto.cmp ne, %[[NARROW]], {{.*}} -> !pypto.tile<i1, [32, 512]>
  // PYPTO: pypto.select %[[MASK]], {{.*}} : !pypto.tile<i1, [32, 512]>, !pypto.tile<f32, [32, 512]>, f32 to !pypto.tile<f32, [32, 512]>
  // PYPTO-NOT: pypto.tile_full "0"{{.*}} : !pypto.tile<i1,
  // CHECK-LABEL: func.func @test_dynamic_cmp_mask_row_lift(
  // CHECK-DAG: %[[LANES:[0-9]+]] = emitpy.call_opaque "pl.cast"({{.*}}) {{.*}}"pl.FP16"
  // CHECK-DAG: %[[ROW:[0-9]+]] = emitpy.call_opaque "pl.reshape"(%[[LANES]]) {{.*}}"[32, 1]"
  // CHECK-DAG: %[[CARRIER:[0-9]+]] = emitpy.call_opaque "pl.tile.full"() {{.*}}"pl.FP16"
  // CHECK: %[[LIFTED:[0-9]+]] = emitpy.call_opaque "pl.row_expand"({{.*}}, %[[ROW]])
  // CHECK: %[[NARROW:[0-9]+]] = emitpy.call_opaque "pl.cast"(%[[LIFTED]]) {{.*}}"pl.INT8"
  // CHECK: %[[MASK:[0-9]+]] = emitpy.call_opaque "pl.tile.cmps"(%[[NARROW]])
  // CHECK: emitpy.call_opaque "pl.tile.select"(%[[MASK]],
  // CHECK-NOT: "pl.BOOL"

  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c512 = arith.constant 512 : index
  %c0_i8 = arith.constant 0 : i8
  %cst_bf16 = arith.constant 0.0 : bf16
  %cst_f32 = arith.constant 0.0 : f32
  %bytes = npuvector.transfer_read %arg0[%c0] [%rows] [%c32], %c0_i8 : memref<2048xi8>, !npuvector<?xi8>
  %data = npuvector.transfer_read %arg1[%c0, %c0] [%rows, %c512] [%c32, %c512], %cst_bf16 : memref<2048x512xbf16>, !npuvector<?x512xbf16>
  %wide = npuvector.extf %data : !npuvector<?x512xbf16> to !npuvector<?x512xf32>
  %zero = npuvector.broadcast %c0_i8[%rows] [%c32] : i8 to !npuvector<?xi8>
  %mask = npuvector.cmpi ne, %bytes, %zero : !npuvector<?xi8> to !npuvector<?xi1>
  %fallback = npuvector.broadcast %cst_f32[%rows, %c512] [%c32, %c512] : f32 to !npuvector<?x512xf32>
  %row_mask = npuvector.broadcast %mask[%rows, %c512] [%c32, %c512] : !npuvector<?xi1> to !npuvector<?x512xi1> {dimension = array<i64: 0>}
  %selected = npuvector.select %row_mask, %wide, %fallback : !npuvector<?x512xi1>, !npuvector<?x512xf32>
  npuvector.transfer_write %selected, %arg2[%c0, %c0] : !npuvector<?x512xf32>, memref<2048x512xf32>
  return
}
// -----

// Integer narrowing keeps the low bits: pl.cast saturates integer destinations
// by default, so trunci asks for the non-saturating conversion. A zero
// extension of a byte is legalized before this conversion (LegalizeTypeForAscend
// widens it signed and masks the source bits), so extui is the plain widening.

func.func @test_int_narrow_and_zero_extend(%arg0 : memref<8xi32>, %arg1 : memref<8xi8>, %arg2 : memref<8xi32>) {
  // CHECK-LABEL: func.func @test_int_narrow_and_zero_extend(
  // CHECK: %[[WIDE:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[NARROW:.*]] = emitpy.call_opaque "pl.cast"(%[[WIDE]]) {args = [0 : index, #emitpy.opaque<"pl.INT8">, #emitpy.opaque<"\22off\22">], keyword_args = ["", "", "saturation_mode"]}
  // CHECK: %[[BITS:.*]] = emitpy.call_opaque "pl.load"(%arg1)
  // CHECK: %[[ZEROED:.*]] = emitpy.call_opaque "pl.cast"(%[[BITS]]) {args = [0 : index, #emitpy.opaque<"pl.INT32">], keyword_args = ["", ""]}
  // CHECK: %[[MASKED:.*]] = emitpy.call_opaque "pl.cast"(%[[NARROW]]) {args = [0 : index, #emitpy.opaque<"pl.INT32">], keyword_args = ["", ""]}
  // CHECK: %[[SUM:.*]] = emitpy.call_opaque "pl.add"(%[[ZEROED]], %[[MASKED]])
  // CHECK-NOT: pl.and_
  // CHECK: emitpy.call_opaque "pl.store"({{%[0-9]+}}, {{.*}})

  // PYPTO-LABEL: func.func @test_int_narrow_and_zero_extend(
  // PYPTO: %[[NARROW:.*]] = pypto.cast {{.*}} {saturation_mode = "off"} : {{.*}} to !pypto.tile<i8, [8]>
  // PYPTO: %[[ZEROED:.*]] = pypto.cast {{.*}} : !pypto.tile<i8, [8]> to !pypto.tile<i32, [8]>
  // PYPTO: %[[MASKED:.*]] = pypto.cast %[[NARROW]] : !pypto.tile<i8, [8]> to !pypto.tile<i32, [8]>
  // PYPTO: pypto.add %[[ZEROED]], %[[MASKED]] : {{.*}} to !pypto.tile<i32, [8]>
  // PYPTO-NOT: pypto.and

  %c0 = arith.constant 0 : index
  %cst32 = arith.constant 0 : i32
  %cst8 = arith.constant 0 : i8
  %wide = npuvector.transfer_read %arg0[%c0], %cst32 : memref<8xi32>, !npuvector<8xi32>
  %narrow = npuvector.trunci %wide : !npuvector<8xi32> to !npuvector<8xi8>
  %bits = npuvector.transfer_read %arg1[%c0], %cst8 : memref<8xi8>, !npuvector<8xi8>
  %zeroed = npuvector.extui %bits : !npuvector<8xi8> to !npuvector<8xi32>
  %roundtrip = npuvector.extui %narrow : !npuvector<8xi8> to !npuvector<8xi32>
  %sum = arith.addi %zeroed, %roundtrip : !npuvector<8xi32>
  npuvector.transfer_write %sum, %arg2[%c0] : !npuvector<8xi32>, memref<8xi32>
  return
}

// -----

// A dynamic tile widened and masked in LegalizeTypeForAscend (`and(extsi(x),
// 255)`) reaches a dynamic rank-1 store through the bitwise ops. They keep
// the read's allocation like the arithmetic ones, so the store still names
// the `[1, N]` bound the read allocated, and so does the tile-scalar mul
// fused after them: its result type resolves through the `and`.

func.func @test_dynamic_and_rank_one_store(%arg0: memref<2048xi8>, %arg1: memref<2048xi32>, %arg2: memref<2048xi32>, %n: index) {
  // CHECK-LABEL: func.func @test_dynamic_and_rank_one_store(
  // CHECK: emitpy.call_opaque "pl.and_"({{.*}}, {{.*}}) : (!emitpy.opaque<"pl.Tile{{\[}}[64], pl.INT32{{\]}}">
  // CHECK: %[[MUL:.*]] = emitpy.call_opaque "pl.mul"({{.*}}, {{.*}})
  // CHECK: emitpy.call_opaque "pl.store"({{.*}}, {{.*}}) {args = [0 : index, #emitpy.opaque<"[0]">, 1 : index]

  // PYPTO-LABEL: func.func @test_dynamic_and_rank_one_store(
  // PYPTO: %[[CAST:.*]] = pypto.cast {{.*}} : !pypto.tile<i8, [64]> to !pypto.tile<i32, [64]>
  // PYPTO: %[[OTHER:.*]] = pypto.load {{.*}} -> !pypto.tile<i32, [64]>
  // PYPTO: %[[AND:.*]] = pypto.and %[[CAST]], %[[OTHER]] : {{.*}} to !pypto.tile<i32, [64]>
  // PYPTO: %[[SCALED:.*]] = pypto.mul %[[AND]], {{.*}} : !pypto.tile<i32, [64]>, i32 to !pypto.tile<i32, [64]>
  // PYPTO: pypto.store %[[SCALED]], {{.*}} : !pypto.tile<i32, [64]>, memref<2048xi32>

  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c0_i8 = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %scale = arith.constant 8388608 : i32
  %bits = npuvector.transfer_read %arg0[%c0] [%n] [%c64], %c0_i8 : memref<2048xi8>, !npuvector<?xi8>
  %wide = npuvector.extsi %bits : !npuvector<?xi8> to !npuvector<?xi32>
  %mask = npuvector.transfer_read %arg1[%c0] [%n] [%c64], %c0_i32 : memref<2048xi32>, !npuvector<?xi32>
  %masked = arith.andi %wide, %mask : !npuvector<?xi32>
  %splat = npuvector.broadcast %scale[%n] [%c64] : i32 to !npuvector<?xi32>
  %scaled = arith.muli %masked, %splat : !npuvector<?xi32>
  npuvector.transfer_write %scaled, %arg2[%c0] : !npuvector<?xi32>, memref<2048xi32>
  return
}

// -----
// A scalar read from a [40, 1] column parameter (one scalar per row) goes
// through the parameter's collapsed 1-D view: ptoas gives the column a DN
// layout and the pto-isa tload static assert rejects the RowMajor tile of the
// 2-D load on the board, while the 1-D view is an ND tensor.
func.func @test_load_scalar_from_column_parameter(%arg0 : memref<40x1xi32>, %arg1 : memref<32xi32>) {
  // CHECK-LABEL: func.func @test_load_scalar_from_column_parameter(
  // PYPTO-LABEL: func.func @test_load_scalar_from_column_parameter(
  // PYPTO: %[[VIEW:.*]] = pypto.reshape %arg0 : memref<40x1xi32> to memref<40xi32>
  // PYPTO: %[[SCALAR:.*]] = pypto.load %[[VIEW]][%{{.*}}] : memref<40xi32> -> !pypto.tile<i32, [1]>
  // PYPTO: pypto.row_expand {{.*}} : !pypto.tile<i32, [1, 32]>, !pypto.tile<i32, [1, 1]> to !pypto.tile<i32, [1, 32]>
  // PYPTO-NOT: pypto.load {{.*}}memref<40x1xi32>
  // PYPTO-NOT: pypto.load {{.*}}!pypto.tile<i32, [1, 1]>

  %c0 = arith.constant 0 : index
  %row = arith.constant 3 : index
  %pad = arith.constant 0 : i32
  %v = npuvector.transfer_read %arg1[%c0], %pad : memref<32xi32>, !npuvector<32xi32>
  %s = npuvector.transfer_read %arg0[%row, %c0], %pad : memref<40x1xi32>, !npuvector.i32
  %b = npuvector.broadcast %s : !npuvector.i32 to !npuvector<32xi32>
  %r = arith.addi %b, %v : !npuvector<32xi32>
  npuvector.transfer_write %r, %arg1[%c0] : !npuvector<32xi32>, memref<32xi32>
  return
}

// -----

// A rank-0 tile broadcast onto a vector is the pure row broadcast: the
// singleton is re-viewed as a [1, 1] column and expanded onto a zero carrier
// of one row, and the first-row slice crops the result back to the vector.
// pypto-align-shape then grows the carrier and the column to the column's
// aligned row count together, which the pure broadcast's equal-row rule
// demands.

func.func @test_rank0_tile_broadcast(%arg0: memref<1xi64>, %arg1: memref<8xi8>) {
  // CHECK-LABEL: func.func @test_rank0_tile_broadcast(
  // CHECK: emitpy.call_opaque "pl.row_expand"({{.*}}, {{.*}}) : (!emitpy.opaque<"pl.Tile{{\[}}[1, 8], pl.INT8{{\]}}">, !emitpy.opaque<"pl.Tile{{\[}}[1, 1], pl.INT8{{\]}}">) -> !emitpy.opaque<"pl.Tile{{\[}}[1, 8], pl.INT8{{\]}}">
  // CHECK-NOT: "pl.row_expand_add"

  // PYPTO-LABEL: func.func @test_rank0_tile_broadcast(
  // PYPTO: %[[SCALAR:.*]] = pypto.load {{.*}} -> !pypto.tile<i64, [1]>
  // PYPTO: %[[NARROW:.*]] = pypto.cast %[[SCALAR]]{{.*}} : !pypto.tile<i64, [1]> to !pypto.tile<i8, [1]>
  // PYPTO-DAG: %[[CARRIER:.*]] = pypto.tile_full "0" : !pypto.tile<i8, [1, 8]>
  // PYPTO-DAG: %[[COLUMN:.*]] = pypto.reshape %[[NARROW]] : !pypto.tile<i8, [1]> to !pypto.tile<i8, [1, 1]>
  // PYPTO: %[[EXPANDED:.*]] = pypto.row_expand %[[CARRIER]], %[[COLUMN]] : !pypto.tile<i8, [1, 8]>, !pypto.tile<i8, [1, 1]> to !pypto.tile<i8, [1, 8]>
  // PYPTO: %[[ROW:.*]] = pypto.slice %[[EXPANDED]][{{.*}}], [1, 8] : !pypto.tile<i8, [1, 8]> to !pypto.tile<i8, [1, 8]>
  // PYPTO: %[[VECTOR:.*]] = pypto.reshape %[[ROW]] : !pypto.tile<i8, [1, 8]> to !pypto.tile<i8, [8]>
  // PYPTO: pypto.store %[[VECTOR]], {{.*}} : !pypto.tile<i8, [8]>, memref<8xi8>
  // PYPTO-NOT: pypto.row_expand_add

  %c0_i64 = arith.constant 0 : i64
  %c0 = arith.constant 0 : index
  %collapse = memref.collapse_shape %arg0 [] : memref<1xi64> into memref<i64>
  %scalar = npuvector.transfer_read %collapse[], %c0_i64 : memref<i64>, !npuvector.i64
  %narrow = npuvector.trunci %scalar : !npuvector.i64 to !npuvector.i8
  %vector = npuvector.broadcast %narrow : !npuvector.i8 to !npuvector<8xi8>
  npuvector.transfer_write %vector, %arg1[%c0] : !npuvector<8xi8>, memref<8xi8>
  return
}

// -----

// Integer scalar broadcasts fuse onto the scalar forms of the bitwise ops,
// the shifts and the integer clamps, so no carrier tile is materialized.
func.func @test_scalar_broadcast_int_bitwise_fusion(%arg0 : memref<1x8xi32>, %arg1 : memref<1x8xi32>, %arg2 : memref<1x8xi32>, %arg3 : memref<1x8xi32>, %arg4 : memref<1x8xi32>, %arg5 : memref<1x8xi32>, %arg6 : memref<1x8xi32>) {
  // CHECK-LABEL: func.func @test_scalar_broadcast_int_bitwise_fusion(
  // CHECK: %[[C3:.*]] = emitpy.call_opaque "pl.const"() {{.*}}"3"{{.*}}pl.INT32
  // CHECK: %[[C5:.*]] = emitpy.call_opaque "pl.const"() {{.*}}"5"{{.*}}pl.INT32
  // CHECK-NOT: "pl.tile.full"
  // CHECK: %[[V:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[A:.*]] = emitpy.call_opaque "pl.and_"(%[[V]], %[[C3]])
  // CHECK: %[[O:.*]] = emitpy.call_opaque "pl.or_"(%[[A]], %[[C3]])
  // CHECK: %[[S:.*]] = emitpy.call_opaque "pl.shl"(%[[O]], %[[C5]])
  // CHECK: %[[R:.*]] = emitpy.call_opaque "pl.shr"(%[[S]], %[[C5]])
  // CHECK: %[[UP:.*]] = emitpy.call_opaque "pl.maximums"(%[[R]], %[[C3]])
  // CHECK: %[[MN:.*]] = emitpy.call_opaque "pl.minimums"(%[[UP]], %[[C5]])
  // CHECK-NOT: "pl.tile.full"
  // CHECK: emitpy.call_opaque "pl.store"(%[[MN]], %arg6)

  // PYPTO-LABEL: func.func @test_scalar_broadcast_int_bitwise_fusion(
  // PYPTO: %[[C3:.*]] = pypto.constant "3" : i32
  // PYPTO: %[[C5:.*]] = pypto.constant "5" : i32
  // PYPTO: %[[V:.*]] = pypto.load %arg0[{{.*}}] : memref<1x8xi32> -> !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[A:.*]] = pypto.and %[[V]], %[[C3]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[O:.*]] = pypto.or %[[A]], %[[C3]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[S:.*]] = pypto.shl %[[O]], %[[C5]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[R:.*]] = pypto.shr %[[S]], %[[C5]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[UP:.*]] = pypto.maximums %[[R]], %[[C3]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[MN:.*]] = pypto.minimums %[[UP]], %[[C5]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: pypto.store %[[MN]], %arg6[{{.*}}]

  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %b3 = npuvector.broadcast %c3 : i32 to !npuvector<1x8xi32>
  %b5 = npuvector.broadcast %c5 : i32 to !npuvector<1x8xi32>
  %v = npuvector.transfer_read %arg0[%c0, %c0], %c0_i32 : memref<1x8xi32>, !npuvector<1x8xi32>
  %a = arith.andi %v, %b3 : !npuvector<1x8xi32>
  npuvector.transfer_write %a, %arg1[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  %o = arith.ori %b3, %a : !npuvector<1x8xi32>
  npuvector.transfer_write %o, %arg2[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  %s = arith.shli %o, %b5 : !npuvector<1x8xi32>
  npuvector.transfer_write %s, %arg3[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  %r = arith.shrsi %s, %b5 : !npuvector<1x8xi32>
  npuvector.transfer_write %r, %arg4[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  %up = arith.maxsi %r, %b3 : !npuvector<1x8xi32>
  npuvector.transfer_write %up, %arg5[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  %mn = arith.minsi %up, %b5 : !npuvector<1x8xi32>
  npuvector.transfer_write %mn, %arg6[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  return
}

// -----

// On a target whose tile-scalar and/or take 8/16-bit integers only, the i32
// and/or keep a `tile.full` carrier and lower onto the tile/tile form, while
// the shift still fuses onto its tile-scalar form.
func.func @test_scalar_broadcast_int_bitwise_wide(%arg0 : memref<1x8xi32>, %arg1 : memref<1x8xi32>, %arg2 : memref<1x8xi32>) attributes {arch = "Ascend910B4"} {
  // CHECK-LABEL: func.func @test_scalar_broadcast_int_bitwise_wide(
  // CHECK-DAG: %[[C5:.*]] = emitpy.call_opaque "pl.const"() {{.*}}"5"{{.*}}pl.INT32
  // CHECK-DAG: %[[B3:.*]] = emitpy.call_opaque "pl.tile.full"() {{.*}}"pl.const(3, pl.INT32)"
  // CHECK-DAG: %[[V:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[A:.*]] = emitpy.call_opaque "pl.and_"(%[[V]], %[[B3]])
  // CHECK: %[[O:.*]] = emitpy.call_opaque "pl.or_"(%[[B3]], %[[A]])
  // CHECK: %[[S:.*]] = emitpy.call_opaque "pl.shl"(%[[O]], %[[C5]])
  // CHECK: emitpy.call_opaque "pl.store"(%[[S]], %arg2)

  // PYPTO-LABEL: func.func @test_scalar_broadcast_int_bitwise_wide(
  // PYPTO-DAG: %[[C5:.*]] = pypto.constant "5" : i32
  // PYPTO-DAG: %[[B3:.*]] = pypto.tile_full "3" : !pypto.tile<i32, [1, 8]>
  // PYPTO-DAG: %[[V:.*]] = pypto.load %arg0[{{.*}}] : memref<1x8xi32> -> !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[A:.*]] = pypto.and %[[V]], %[[B3]] : !pypto.tile<i32, [1, 8]>, !pypto.tile<i32, [1, 8]> to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[O:.*]] = pypto.or %[[B3]], %[[A]] : !pypto.tile<i32, [1, 8]>, !pypto.tile<i32, [1, 8]> to !pypto.tile<i32, [1, 8]>
  // PYPTO: %[[S:.*]] = pypto.shl %[[O]], %[[C5]] : !pypto.tile<i32, [1, 8]>, i32 to !pypto.tile<i32, [1, 8]>
  // PYPTO: pypto.store %[[S]], %arg2[{{.*}}]

  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %b3 = npuvector.broadcast %c3 : i32 to !npuvector<1x8xi32>
  %b5 = npuvector.broadcast %c5 : i32 to !npuvector<1x8xi32>
  %v = npuvector.transfer_read %arg0[%c0, %c0], %c0_i32 : memref<1x8xi32>, !npuvector<1x8xi32>
  %a = arith.andi %v, %b3 : !npuvector<1x8xi32>
  npuvector.transfer_write %a, %arg1[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  %o = arith.ori %b3, %a : !npuvector<1x8xi32>
  %s = arith.shli %o, %b5 : !npuvector<1x8xi32>
  npuvector.transfer_write %s, %arg2[%c0, %c0] : !npuvector<1x8xi32>, memref<1x8xi32>
  return
}

// -----

// The 8/16-bit and/or still fuse onto the tile-scalar form on that target,
// so no carrier tile is materialized.
func.func @test_scalar_broadcast_int_bitwise_narrow(%arg0 : memref<1x8xi16>, %arg1 : memref<1x8xi16>, %arg2 : memref<1x8xi16>) attributes {arch = "Ascend910B4"} {
  // CHECK-LABEL: func.func @test_scalar_broadcast_int_bitwise_narrow(
  // CHECK-DAG: %[[C3:.*]] = emitpy.call_opaque "pl.const"() {{.*}}"3"{{.*}}pl.INT16
  // CHECK-NOT: "pl.tile.full"
  // CHECK: %[[V:.*]] = emitpy.call_opaque "pl.load"(%arg0)
  // CHECK: %[[A:.*]] = emitpy.call_opaque "pl.and_"(%[[V]], %[[C3]])
  // CHECK: %[[O:.*]] = emitpy.call_opaque "pl.or_"(%[[A]], %[[C3]])
  // CHECK-NOT: "pl.tile.full"
  // CHECK: emitpy.call_opaque "pl.store"(%[[O]], %arg2)

  // PYPTO-LABEL: func.func @test_scalar_broadcast_int_bitwise_narrow(
  // PYPTO-DAG: %[[C3:.*]] = pypto.constant "3" : i16
  // PYPTO-NOT: pypto.tile_full
  // PYPTO: %[[V:.*]] = pypto.load %arg0[{{.*}}] : memref<1x8xi16> -> !pypto.tile<i16, [1, 8]>
  // PYPTO: %[[A:.*]] = pypto.and %[[V]], %[[C3]] : !pypto.tile<i16, [1, 8]>, i16 to !pypto.tile<i16, [1, 8]>
  // PYPTO: %[[O:.*]] = pypto.or %[[A]], %[[C3]] : !pypto.tile<i16, [1, 8]>, i16 to !pypto.tile<i16, [1, 8]>
  // PYPTO-NOT: pypto.tile_full
  // PYPTO: pypto.store %[[O]], %arg2[{{.*}}]

  %c0 = arith.constant 0 : index
  %c0_i16 = arith.constant 0 : i16
  %c3 = arith.constant 3 : i16
  %b3 = npuvector.broadcast %c3 : i16 to !npuvector<1x8xi16>
  %v = npuvector.transfer_read %arg0[%c0, %c0], %c0_i16 : memref<1x8xi16>, !npuvector<1x8xi16>
  %a = arith.andi %v, %b3 : !npuvector<1x8xi16>
  npuvector.transfer_write %a, %arg1[%c0, %c0] : !npuvector<1x8xi16>, memref<1x8xi16>
  %o = arith.ori %b3, %a : !npuvector<1x8xi16>
  npuvector.transfer_write %o, %arg2[%c0, %c0] : !npuvector<1x8xi16>, memref<1x8xi16>
  return
}
