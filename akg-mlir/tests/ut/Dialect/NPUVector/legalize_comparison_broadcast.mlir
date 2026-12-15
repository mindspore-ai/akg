// RUN: akg-opt %s --legalize-npuvector-comparison-broadcast | FileCheck %s

// CHECK-LABEL: func.func @cmpf_row_lift
// CHECK-SAME: %[[A:.*]]: !npuvector<16xf32>, %[[B:.*]]: !npuvector<16xf32>
func.func @cmpf_row_lift(%a: !npuvector<16xf32>, %b: !npuvector<16xf32>) -> !npuvector<16x32xi1> {
  // CHECK: %[[A2:.*]] = npuvector.broadcast %[[A]] : !npuvector<16xf32> to !npuvector<16x32xf32> {dimension = array<i64: 0>}
  // CHECK: %[[B2:.*]] = npuvector.broadcast %[[B]] : !npuvector<16xf32> to !npuvector<16x32xf32> {dimension = array<i64: 0>}
  // CHECK: %[[MASK:.*]] = npuvector.cmpf oeq, %[[A2]], %[[B2]] : !npuvector<16x32xf32> to !npuvector<16x32xi1>
  // CHECK-NOT: npuvector.broadcast %{{.*}} : !npuvector<16xi1>
  %mask = npuvector.cmpf oeq, %a, %b : !npuvector<16xf32> to !npuvector<16xi1>
  %lifted = npuvector.broadcast %mask : !npuvector<16xi1> to !npuvector<16x32xi1> {dimension = array<i64: 0>}
  return %lifted : !npuvector<16x32xi1>
}

// -----

// CHECK-LABEL: func.func @cmpi_col_lift
// CHECK-SAME: %[[X:.*]]: !npuvector<6xi32>, %[[Y:.*]]: !npuvector<6xi32>
func.func @cmpi_col_lift(%x: !npuvector<6xi32>, %y: !npuvector<6xi32>) -> !npuvector<2x6xi1> {
  // CHECK: %[[X2:.*]] = npuvector.broadcast %[[X]] : !npuvector<6xi32> to !npuvector<2x6xi32> {dimension = array<i64: 1>}
  // CHECK: %[[Y2:.*]] = npuvector.broadcast %[[Y]] : !npuvector<6xi32> to !npuvector<2x6xi32> {dimension = array<i64: 1>}
  // CHECK: %[[MASK:.*]] = npuvector.cmpi slt, %[[X2]], %[[Y2]] : !npuvector<2x6xi32> to !npuvector<2x6xi1>
  %mask = npuvector.cmpi slt, %x, %y : !npuvector<6xi32> to !npuvector<6xi1>
  %lifted = npuvector.broadcast %mask : !npuvector<6xi1> to !npuvector<2x6xi1> {dimension = array<i64: 1>}
  return %lifted : !npuvector<2x6xi1>
}

// -----

// A broadcast that keeps the shape only retypes the comparison.
// CHECK-LABEL: func.func @cmp_same_shape
// CHECK-SAME: %[[X:.*]]: !npuvector<4x8xi32>, %[[Y:.*]]: !npuvector<4x8xi32>
func.func @cmp_same_shape(%x: !npuvector<4x8xi32>, %y: !npuvector<4x8xi32>) -> !npuvector<4x8xi1> {
  // CHECK: %[[MASK:.*]] = npuvector.cmpi eq, %[[X]], %[[Y]] : !npuvector<4x8xi32> to !npuvector<4x8xi1>
  // CHECK-NOT: npuvector.broadcast
  %mask = npuvector.cmpi eq, %x, %y : !npuvector<4x8xi32> to !npuvector<4x8xi1>
  %same = npuvector.broadcast %mask : !npuvector<4x8xi1> to !npuvector<4x8xi1>
  return %same : !npuvector<4x8xi1>
}

// -----

// Dynamic extents carry over to the operand broadcasts.
// CHECK-LABEL: func.func @cmp_dynamic_lift
// CHECK-SAME: %[[A:.*]]: !npuvector<?xf32>, %[[B:.*]]: !npuvector<?xf32>, %[[N:.*]]: index, %[[C:.*]]: index
func.func @cmp_dynamic_lift(%a: !npuvector<?xf32>, %b: !npuvector<?xf32>, %n: index, %c: index) -> !npuvector<?x?xi1> {
  // CHECK: %[[A2:.*]] = npuvector.broadcast %[[A]][%[[N]], %[[C]]] : !npuvector<?xf32> to !npuvector<?x?xf32>
  // CHECK: %[[B2:.*]] = npuvector.broadcast %[[B]][%[[N]], %[[C]]] : !npuvector<?xf32> to !npuvector<?x?xf32>
  // CHECK: %[[MASK:.*]] = npuvector.cmpf ogt, %[[A2]], %[[B2]] : !npuvector<?x?xf32> to !npuvector<?x?xi1>
  %mask = npuvector.cmpf ogt, %a, %b : !npuvector<?xf32> to !npuvector<?xi1>
  %lifted = npuvector.broadcast %mask[%n, %c] : !npuvector<?xi1> to !npuvector<?x?xi1>
  return %lifted : !npuvector<?x?xi1>
}

// -----

// The original comparison stays for its other users, and broadcasts of
// non-comparison sources keep their shape.
// CHECK-LABEL: func.func @cmp_multi_user
// CHECK-SAME: %[[A:.*]]: !npuvector<16xf32>, %[[B:.*]]: !npuvector<16xf32>, %[[T:.*]]: !npuvector<16xi1>, %[[F:.*]]: !npuvector<16xi1>
func.func @cmp_multi_user(%a: !npuvector<16xf32>, %b: !npuvector<16xf32>, %t: !npuvector<16xi1>, %f: !npuvector<16xi1>) -> (!npuvector<16xi1>, !npuvector<16x32xi1>) {
  // CHECK: %[[MASK:.*]] = npuvector.cmpf one, %[[A]], %[[B]] : !npuvector<16xf32> to !npuvector<16xi1>
  // CHECK: %[[SEL:.*]] = npuvector.select %[[MASK]], %[[T]], %[[F]] : !npuvector<16xi1>, !npuvector<16xi1>
  // CHECK: %[[A2:.*]] = npuvector.broadcast %[[A]] : !npuvector<16xf32> to !npuvector<16x32xf32> {dimension = array<i64: 0>}
  // CHECK: %[[B2:.*]] = npuvector.broadcast %[[B]] : !npuvector<16xf32> to !npuvector<16x32xf32> {dimension = array<i64: 0>}
  // CHECK: %[[MASK2:.*]] = npuvector.cmpf one, %[[A2]], %[[B2]] : !npuvector<16x32xf32> to !npuvector<16x32xi1>
  // CHECK: %[[T2:.*]] = npuvector.broadcast %[[T]] : !npuvector<16xi1> to !npuvector<16x32xi1> {dimension = array<i64: 0>}
  // CHECK: %[[F2:.*]] = npuvector.broadcast %[[F]] : !npuvector<16xi1> to !npuvector<16x32xi1> {dimension = array<i64: 0>}
  // CHECK: %[[SEL2:.*]] = npuvector.select %[[MASK2]], %[[T2]], %[[F2]] : !npuvector<16x32xi1>, !npuvector<16x32xi1>
  // CHECK: return %[[SEL]], %[[SEL2]]
  %mask = npuvector.cmpf one, %a, %b : !npuvector<16xf32> to !npuvector<16xi1>
  %sel = npuvector.select %mask, %t, %f : !npuvector<16xi1>, !npuvector<16xi1>
  %lifted = npuvector.broadcast %mask : !npuvector<16xi1> to !npuvector<16x32xi1> {dimension = array<i64: 0>}
  %t2 = npuvector.broadcast %t : !npuvector<16xi1> to !npuvector<16x32xi1> {dimension = array<i64: 0>}
  %f2 = npuvector.broadcast %f : !npuvector<16xi1> to !npuvector<16x32xi1> {dimension = array<i64: 0>}
  %sel2 = npuvector.select %lifted, %t2, %f2 : !npuvector<16x32xi1>, !npuvector<16x32xi1>
  return %sel, %sel2 : !npuvector<16xi1>, !npuvector<16x32xi1>
}

// -----

// INT8 lifts through an FP16 carrier: INT8 has no expand on A2/A3, and
// FP16 holds every INT8 value exactly.
// CHECK-LABEL: func.func @cmpi_int8_bridge
// CHECK-SAME: %[[X:.*]]: !npuvector<6xi8>, %[[Y:.*]]: !npuvector<6xi8>
func.func @cmpi_int8_bridge(%x: !npuvector<6xi8>, %y: !npuvector<6xi8>) -> !npuvector<2x6xi1> {
  // CHECK: %[[XF:.*]] = npuvector.sitofp %[[X]] : !npuvector<6xi8> to !npuvector<6xf16>
  // CHECK: %[[X2:.*]] = npuvector.broadcast %[[XF]] : !npuvector<6xf16> to !npuvector<2x6xf16> {dimension = array<i64: 1>}
  // CHECK: %[[XI:.*]] = npuvector.fptosi %[[X2]] : !npuvector<2x6xf16> to !npuvector<2x6xi8>
  // CHECK: %[[YF:.*]] = npuvector.sitofp %[[Y]] : !npuvector<6xi8> to !npuvector<6xf16>
  // CHECK: %[[Y2:.*]] = npuvector.broadcast %[[YF]] : !npuvector<6xf16> to !npuvector<2x6xf16> {dimension = array<i64: 1>}
  // CHECK: %[[YI:.*]] = npuvector.fptosi %[[Y2]] : !npuvector<2x6xf16> to !npuvector<2x6xi8>
  // CHECK: %[[MASK:.*]] = npuvector.cmpi slt, %[[XI]], %[[YI]] : !npuvector<2x6xi8> to !npuvector<2x6xi1>
  %mask = npuvector.cmpi slt, %x, %y : !npuvector<6xi8> to !npuvector<6xi1>
  %lifted = npuvector.broadcast %mask : !npuvector<6xi1> to !npuvector<2x6xi1> {dimension = array<i64: 1>}
  return %lifted : !npuvector<2x6xi1>
}

// -----

// An operand that merely broadcasts a scalar re-broadcasts that scalar
// directly, so it needs no INT8 bridge: a scalar broadcast never expands.
// CHECK-LABEL: func.func @cmp_int8_scalar_rhs
// CHECK-SAME: %[[X:.*]]: !npuvector<6xi8>, %[[S:.*]]: i8
func.func @cmp_int8_scalar_rhs(%x: !npuvector<6xi8>, %s: i8) -> !npuvector<2x6xi1> {
  // CHECK: %[[XF:.*]] = npuvector.sitofp %[[X]] : !npuvector<6xi8> to !npuvector<6xf16>
  // CHECK: %[[X2:.*]] = npuvector.broadcast %[[XF]] : !npuvector<6xf16> to !npuvector<2x6xf16> {dimension = array<i64: 1>}
  // CHECK: %[[XI:.*]] = npuvector.fptosi %[[X2]] : !npuvector<2x6xf16> to !npuvector<2x6xi8>
  // CHECK: %[[S2:.*]] = npuvector.broadcast %[[S]] : i8 to !npuvector<2x6xi8>
  // CHECK: %[[MASK:.*]] = npuvector.cmpi ne, %[[XI]], %[[S2]] : !npuvector<2x6xi8> to !npuvector<2x6xi1>
  %zero = npuvector.broadcast %s : i8 to !npuvector<6xi8>
  %mask = npuvector.cmpi ne, %x, %zero : !npuvector<6xi8> to !npuvector<6xi1>
  %lifted = npuvector.broadcast %mask : !npuvector<6xi1> to !npuvector<2x6xi1> {dimension = array<i64: 1>}
  return %lifted : !npuvector<2x6xi1>
}

// -----

// Broadcasts of non-comparison sources are untouched.
// CHECK-LABEL: func.func @non_cmp_untouched
func.func @non_cmp_untouched(%v: !npuvector<16xf32>) -> !npuvector<16x32xf32> {
  // CHECK: %[[BCAST:.*]] = npuvector.broadcast %{{.*}} : !npuvector<16xf32> to !npuvector<16x32xf32> {dimension = array<i64: 0>}
  // CHECK-NOT: npuvector.cmp
  %lifted = npuvector.broadcast %v : !npuvector<16xf32> to !npuvector<16x32xf32> {dimension = array<i64: 0>}
  return %lifted : !npuvector<16x32xf32>
}
