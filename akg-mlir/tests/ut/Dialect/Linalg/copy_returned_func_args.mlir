// RUN: akg-opt %s --copy-returned-func-args | FileCheck %s

// CHECK-LABEL: func @return_tensor_arg
// CHECK-SAME: (%[[ARG:.*]]: tensor<2x3xf32>)
func.func @return_tensor_arg(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // CHECK: %[[E:.*]] = tensor.empty() : tensor<2x3xf32>
  // CHECK: %[[C:.*]] = linalg.copy ins(%[[ARG]] : tensor<2x3xf32>) outs(%[[E]] : tensor<2x3xf32>) -> tensor<2x3xf32>
  // CHECK: return %[[C]] : tensor<2x3xf32>
  func.return %arg0 : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: func @return_memref_arg
// CHECK-SAME: (%[[ARG:.*]]: memref<4xf32>)
func.func @return_memref_arg(%arg0: memref<4xf32>) -> memref<4xf32> {
  // CHECK: %[[A:.*]] = memref.alloc() : memref<4xf32>
  // CHECK: linalg.copy ins(%[[ARG]] : memref<4xf32>) outs(%[[A]] : memref<4xf32>)
  // CHECK: return %[[A]] : memref<4xf32>
  func.return %arg0 : memref<4xf32>
}

// -----

// CHECK-LABEL: func @return_splat_constant() -> tensor<2x3xf32>
func.func @return_splat_constant() -> tensor<2x3xf32> {
  // CHECK: %[[E:.*]] = tensor.empty() : tensor<2x3xf32>
  // CHECK: %[[S:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK: %[[F:.*]] = linalg.fill ins(%[[S]] : f32) outs(%[[E]] : tensor<2x3xf32>) -> tensor<2x3xf32>
  // CHECK: return %[[F]] : tensor<2x3xf32>
  %cst = arith.constant dense<1.000000e+00> : tensor<2x3xf32>
  func.return %cst : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: func @return_arg_view
// CHECK-SAME: (%[[ARG:.*]]: tensor<2x3x1xf32>) -> (tensor<6xf32>, tensor<6x1xf32>)
func.func @return_arg_view(%arg0: tensor<2x3x1xf32>) -> (tensor<6xf32>, tensor<6x1xf32>) {
  // CHECK: %[[VIEW0:.*]] = tensor.collapse_shape %[[ARG]]
  // CHECK: %[[VIEW1:.*]] = tensor.collapse_shape %[[ARG]]
  // CHECK: %[[E0:.*]] = tensor.empty() : tensor<6xf32>
  // CHECK: %[[C0:.*]] = linalg.copy ins(%[[VIEW0]] : tensor<6xf32>) outs(%[[E0]] : tensor<6xf32>) -> tensor<6xf32>
  // CHECK: %[[E1:.*]] = tensor.empty() : tensor<6x1xf32>
  // CHECK: %[[C1:.*]] = linalg.copy ins(%[[VIEW1]] : tensor<6x1xf32>) outs(%[[E1]] : tensor<6x1xf32>) -> tensor<6x1xf32>
  // CHECK: return %[[C0]], %[[C1]] : tensor<6xf32>, tensor<6x1xf32>
  %collapsed = tensor.collapse_shape %arg0 [[0, 1, 2]] : tensor<2x3x1xf32> into tensor<6xf32>
  %collapsed_1 = tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<2x3x1xf32> into tensor<6x1xf32>
  func.return %collapsed, %collapsed_1 : tensor<6xf32>, tensor<6x1xf32>
}

// -----

// CHECK-LABEL: func @return_aliasing_results
// CHECK-SAME: (%[[ARG:.*]]: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<6xf32>)
func.func @return_aliasing_results(%arg0: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<6xf32>) {
  // CHECK: %[[CST:.*]] = arith.constant 2.000000e+00 : f32
  // CHECK: %[[E:.*]] = tensor.empty() : tensor<2x3xf32>
  // CHECK: %[[F:.*]] = linalg.fill ins(%[[CST]] : f32) outs(%[[E]] : tensor<2x3xf32>) -> tensor<2x3xf32>
  // CHECK: %[[VIEW:.*]] = tensor.collapse_shape %[[F]]
  // CHECK: %[[E2:.*]] = tensor.empty() : tensor<6xf32>
  // CHECK: %[[C:.*]] = linalg.copy ins(%[[VIEW]] : tensor<6xf32>) outs(%[[E2]] : tensor<6xf32>) -> tensor<6xf32>
  // CHECK: return %[[F]], %[[C]] : tensor<2x3xf32>, tensor<6xf32>
  %cst = arith.constant 2.000000e+00 : f32
  %empty = tensor.empty() : tensor<2x3xf32>
  %filled = linalg.fill ins(%cst : f32) outs(%empty : tensor<2x3xf32>) -> tensor<2x3xf32>
  %collapsed = tensor.collapse_shape %filled [[0, 1]] : tensor<2x3xf32> into tensor<6xf32>
  func.return %filled, %collapsed : tensor<2x3xf32>, tensor<6xf32>
}
