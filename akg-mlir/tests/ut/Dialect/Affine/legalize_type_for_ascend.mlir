// RUN: akg-opt %s --legalize-type-for-ascend | FileCheck %s
// RUN: akg-opt %s --legalize-type-for-ascend="enable-i64-to-i32=true" | FileCheck %s --check-prefix=I64
// RUN: akg-opt %s --legalize-type-for-ascend="arch=Ascend910B1" | FileCheck %s --check-prefix=ARCH
// RUN: akg-opt %s --legalize-type-for-ascend="arch=Ascend950PR_9579" | FileCheck %s --check-prefix=REG

// CHECK-LABEL: func.func @test_load_bf16(%arg0: memref<4xbf16>) -> memref<4xbf16> {
// CHECK:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xbf16>
// CHECK:         affine.for %arg1 = 0 to 4 {
// CHECK:           %0 = affine.load %arg0[%arg1] : memref<4xbf16>
// CHECK:           %1 = arith.extf %0 : bf16 to f32
// CHECK:           %2 = arith.addf %1, %1 : f32
// CHECK:           %3 = arith.truncf %2 : f32 to bf16
// CHECK:           affine.store %3, %alloc[%arg1] : memref<4xbf16>
// CHECK:         }
// CHECK:         return %alloc : memref<4xbf16>
// CHECK:       }
// I64-LABEL: func.func @test_load_bf16(%arg0: memref<4xbf16>) -> memref<4xbf16> {
// I64:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xbf16>
// I64:         affine.for %arg1 = 0 to 4 {
// I64:           %0 = affine.load %arg0[%arg1] : memref<4xbf16>
// I64:           %1 = arith.extf %0 : bf16 to f32
// I64:           %2 = arith.addf %1, %1 : f32
// I64:           %3 = arith.truncf %2 : f32 to bf16
// I64:           affine.store %3, %alloc[%arg1] : memref<4xbf16>
// I64:         }
// I64:         return %alloc : memref<4xbf16>
// I64:       }
func.func @test_load_bf16(%arg0: memref<4xbf16>) -> memref<4xbf16> {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xbf16>
  affine.for %arg1 = 0 to 4 {
    %0 = affine.load %arg0[%arg1] : memref<4xbf16>
    %1 = arith.addf %0, %0 : bf16
    affine.store %1, %alloc[%arg1] : memref<4xbf16>
  }
  return %alloc : memref<4xbf16>
}

// CHECK-LABEL: func.func @test_bf16_f32(%arg0: memref<4xbf16>) -> memref<4xf32> {
// CHECK:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xf32>
// CHECK:         affine.for %arg1 = 0 to 4 {
// CHECK:           %0 = affine.load %arg0[%arg1] : memref<4xbf16>
// CHECK:           %1 = arith.extf %0 : bf16 to f32
// CHECK:           %2 = arith.addf %1, %1 : f32
// CHECK:           affine.store %2, %alloc[%arg1] : memref<4xf32>
// CHECK:         }
// CHECK:         return %alloc : memref<4xf32>
// CHECK:       }
// I64-LABEL: func.func @test_bf16_f32(%arg0: memref<4xbf16>) -> memref<4xf32> {
// I64:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xf32>
// I64:         affine.for %arg1 = 0 to 4 {
// I64:           %0 = affine.load %arg0[%arg1] : memref<4xbf16>
// I64:           %1 = arith.extf %0 : bf16 to f32
// I64:           %2 = arith.addf %1, %1 : f32
// I64:           affine.store %2, %alloc[%arg1] : memref<4xf32>
// I64:         }
// I64:         return %alloc : memref<4xf32>
// I64:       }
func.func @test_bf16_f32(%arg0: memref<4xbf16>) -> memref<4xf32> {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xf32>
  affine.for %arg1 = 0 to 4 {
    %0 = affine.load %arg0[%arg1] : memref<4xbf16>
    %1 = arith.addf %0, %0 : bf16
    %2 = arith.extf %1 : bf16 to f32
    affine.store %2, %alloc[%arg1] : memref<4xf32>
  }
  return %alloc : memref<4xf32>
}

// CHECK-LABEL: func.func @test_f32_bf16(%arg0: memref<4xf32>) -> memref<4xbf16> {
// CHECK:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xbf16>
// CHECK:         affine.for %arg1 = 0 to 4 {
// CHECK:           %0 = affine.load %arg0[%arg1] : memref<4xf32>
// CHECK:           %1 = arith.addf %0, %0 : f32
// CHECK:           %2 = arith.truncf %1 : f32 to bf16
// CHECK:           affine.store %2, %alloc[%arg1] : memref<4xbf16>
// CHECK:         }
// CHECK:         return %alloc : memref<4xbf16>
// CHECK:       }
// I64-LABEL: func.func @test_f32_bf16(%arg0: memref<4xf32>) -> memref<4xbf16> {
// I64:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xbf16>
// I64:         affine.for %arg1 = 0 to 4 {
// I64:           %0 = affine.load %arg0[%arg1] : memref<4xf32>
// I64:           %1 = arith.addf %0, %0 : f32
// I64:           %2 = arith.truncf %1 : f32 to bf16
// I64:           affine.store %2, %alloc[%arg1] : memref<4xbf16>
// I64:         }
// I64:         return %alloc : memref<4xbf16>
// I64:       }
func.func @test_f32_bf16(%arg0: memref<4xf32>) -> memref<4xbf16> {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xbf16>
  affine.for %arg1 = 0 to 4 {
    %0 = affine.load %arg0[%arg1] : memref<4xf32>
    %1 = arith.addf %0, %0 : f32
    %2 = arith.truncf %1 : f32 to bf16
    affine.store %2, %alloc[%arg1] : memref<4xbf16>
  }
  return %alloc : memref<4xbf16>
}

// I64-LABEL: func.func @test_load_i64_add(%arg0: memref<4xi64>) -> memref<4xi64> {
// I64:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi64>
// I64:         affine.for %arg1 = 0 to 4 {
// I64:           %0 = affine.load %arg0[%arg1] : memref<4xi64>
// I64:           %1 = arith.trunci %0 : i64 to i32
// I64:           %2 = arith.addi %1, %1 : i32
// I64:           %3 = arith.extsi %2 : i32 to i64
// I64:           affine.store %3, %alloc[%arg1] : memref<4xi64>
// I64:         }
// I64:         return %alloc : memref<4xi64>
// I64:       }
func.func @test_load_i64_add(%arg0: memref<4xi64>) -> memref<4xi64> {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi64>
  affine.for %arg1 = 0 to 4 {
    %0 = affine.load %arg0[%arg1] : memref<4xi64>
    %1 = arith.addi %0, %0 : i64
    affine.store %1, %alloc[%arg1] : memref<4xi64>
  }
  return %alloc : memref<4xi64>
}

// I64-LABEL: func.func @test_i64_constant(%arg0: memref<4xi64>) -> memref<4xi64> {
// I64:         %c1_i32 = arith.constant 1 : i32
// I64:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi64>
// I64:         affine.for %arg1 = 0 to 4 {
// I64:           %0 = affine.load %arg0[%arg1] : memref<4xi64>
// I64:           %1 = arith.trunci %0 : i64 to i32
// I64:           %2 = arith.addi %1, %c1_i32 : i32
// I64:           %3 = arith.extsi %2 : i32 to i64
// I64:           affine.store %3, %alloc[%arg1] : memref<4xi64>
// I64:         }
// I64:         return %alloc : memref<4xi64>
// I64:       }
func.func @test_i64_constant(%arg0: memref<4xi64>) -> memref<4xi64> {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi64>
  affine.for %arg1 = 0 to 4 {
    %0 = affine.load %arg0[%arg1] : memref<4xi64>
    %c1 = arith.constant 1 : i64
    %1 = arith.addi %0, %c1 : i64
    affine.store %1, %alloc[%arg1] : memref<4xi64>
  }
  return %alloc : memref<4xi64>
}

// I64-LABEL: func.func @test_i64_for_iter_arg(%arg0: memref<4xi64>, %arg1: memref<1xi64>) -> memref<1xi64> {
// I64:         %c0 = arith.constant 0 : index
// I64:         %c0_i32 = arith.constant 0 : i32
// I64:         affine.for %arg2 = 0 to 4 iter_args(%arg3 = %c0_i32) -> (i32) {
// I64:           %2 = affine.load %arg0[%arg2] : memref<4xi64>
// I64:           %3 = arith.trunci %2 : i64 to i32
// I64:           %4 = arith.addi %arg3, %3 : i32
// I64:           affine.yield %4 : i32
// I64:         }
// I64:         %1 = arith.extsi %0 : i32 to i64
// I64:         affine.store %1, %arg1[%c0] : memref<1xi64>
// I64:         return %arg1 : memref<1xi64>
// I64:       }
func.func @test_i64_for_iter_arg(%arg0: memref<4xi64>, %arg1: memref<1xi64>) -> memref<1xi64> {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = affine.for %arg2 = 0 to 4 iter_args(%arg3 = %c0_i64) -> i64 {
    %1 = affine.load %arg0[%arg2] : memref<4xi64>
    %2 = arith.addi %arg3, %1 : i64
    affine.yield %2 : i64
  }
  affine.store %0, %arg1[%c0] : memref<1xi64>
  return %arg1 : memref<1xi64>
}

// I64-LABEL: func.func @test_i8_to_i64_with_compute(%arg0: memref<4xi8>, %arg1: memref<4xi64>) -> memref<4xi64> {
// I64:         %c10_i32 = arith.constant 10 : i32
// I64:         %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi64>
// I64:         affine.for %arg2 = 0 to 4 {
// I64:           %0 = affine.load %arg0[%arg2] : memref<4xi8>
// I64:           %1 = arith.sitofp %0 : i8 to f16
// I64:           %2 = arith.fptosi %1 : f16 to i32
// I64:           %3 = affine.load %arg1[%arg2] : memref<4xi64>
// I64:           %4 = arith.trunci %3 : i64 to i32
// I64:           %5 = arith.addi %2, %4 : i32
// I64:           %6 = arith.muli %5, %c10_i32 : i32
// I64:           %7 = arith.extsi %6 : i32 to i64
// I64:           affine.store %7, %alloc[%arg2] : memref<4xi64>
// I64:         }
// I64:         return %alloc : memref<4xi64>
// I64:       }
func.func @test_i8_to_i64_with_compute(%arg0: memref<4xi8>, %arg1: memref<4xi64>) -> memref<4xi64> {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<4xi64>
  affine.for %arg2 = 0 to 4 {
    %0 = affine.load %arg0[%arg2] : memref<4xi8>
    %1 = arith.extsi %0 : i8 to i64
    %2 = affine.load %arg1[%arg2] : memref<4xi64>
    %3 = arith.addi %1, %2 : i64
    %c10 = arith.constant 10 : i64
    %4 = arith.muli %3, %c10 : i64
    affine.store %4, %alloc[%arg2] : memref<4xi64>
  }
  return %alloc : memref<4xi64>
}

// CHECK-LABEL: func.func @test_int_ext_default(
// CHECK:       %[[U8F:.*]] = arith.sitofp %arg0 : i8 to f16
// CHECK:       %[[U8W:.*]] = arith.fptosi %[[U8F]] : f16 to i32
// CHECK:       arith.andi %[[U8W]], %{{.*}} : i32
// CHECK:       %[[S8F:.*]] = arith.sitofp %arg0 : i8 to f16
// CHECK:       arith.fptosi %[[S8F]] : f16 to i32
// CHECK:       %[[UBF:.*]] = arith.uitofp %arg1 : i1 to f16
// CHECK:       arith.fptosi %[[UBF]] : f16 to i32
// CHECK:       %[[SBF:.*]] = arith.uitofp %arg1 : i1 to f16
// CHECK:       %[[SBW:.*]] = arith.fptosi %[[SBF]] : f16 to i32
// CHECK:       arith.subi %{{.*}}, %[[SBW]] : i32
// Reg-based targets extend i1/i8 -> i32 natively.
// REG-LABEL:   func.func @test_int_ext_default(
// REG:         arith.extui %arg0 : i8 to i32
// REG:         arith.extsi %arg0 : i8 to i32
// REG:         arith.extui %arg1 : i1 to i32
// REG:         arith.extsi %arg1 : i1 to i32
func.func @test_int_ext_default(%arg0: i8, %arg1: i1) -> (i32, i32, i32, i32) {
  %0 = arith.extui %arg0 : i8 to i32
  %1 = arith.extsi %arg0 : i8 to i32
  %2 = arith.extui %arg1 : i1 to i32
  %3 = arith.extsi %arg1 : i1 to i32
  return %0, %1, %2, %3 : i32, i32, i32, i32
}

// CHECK-LABEL: func.func @test_i8_to_f32(%arg0: i8) -> f32 {
// CHECK:         %[[UF16:.*]] = arith.uitofp %arg0 : i8 to f16
// CHECK:         %[[UF32:.*]] = arith.extf %[[UF16]] : f16 to f32
// CHECK:         %[[SF16:.*]] = arith.sitofp %arg0 : i8 to f16
// CHECK:         %[[SF32:.*]] = arith.extf %[[SF16]] : f16 to f32
func.func @test_i8_to_f32(%arg0: i8) -> f32 {
  %0 = arith.uitofp %arg0 : i8 to f32
  %1 = arith.sitofp %arg0 : i8 to f32
  %2 = arith.addf %0, %1 : f32
  return %2 : f32
}

// Zero-extending a truncated value keeps the low bits, so the pair folds into
// a mask in the wide domain. The narrowing hop must not survive: PyPTO has no
// native INT32 -> INT8 conversion and legalizes it through FP16 with
// destination saturation on, which clamps instead of truncating.

// CHECK-LABEL: func.func @test_extui_of_trunci(
// CHECK-NOT:   arith.trunci
// CHECK:       %[[MASK:.*]] = arith.constant 255 : i32
// CHECK:       %[[AND:.*]] = arith.andi %arg0, %[[MASK]] : i32
// CHECK:       return %[[AND]] : i32
// Reg-based targets keep the native narrowing/extension pair untouched.
// REG-LABEL: func.func @test_extui_of_trunci(
// REG:         arith.trunci %arg0 : i32 to i8
// REG:         arith.extui %{{.*}} : i8 to i32
func.func @test_extui_of_trunci(%arg0: i32) -> i32 {
  %0 = arith.trunci %arg0 : i32 to i8
  %1 = arith.extui %0 : i8 to i32
  return %1 : i32
}

// A narrowing result shared with other users folds the extension into a mask;
// the remaining user still gets exact truncation via the masked FP16 bridge
// instead of the saturating cast.
// CHECK-LABEL: func.func @test_extui_of_trunci_multi_use(
// CHECK:       arith.andi %arg0, %{{.*}} : i32
// CHECK:       arith.sitofp %{{.*}} : i32 to f16
// CHECK:       %[[NARROW:.*]] = arith.fptosi %{{.*}} : f16 to i8
// CHECK:       %[[AND:.*]] = arith.andi %arg0, %{{.*}} : i32
// CHECK:       %[[SF:.*]] = arith.sitofp %[[NARROW]] : i8 to f16
// CHECK:       %[[SEXT:.*]] = arith.fptosi %[[SF]] : f16 to i32
// CHECK:       return %[[AND]], %[[SEXT]] : i32, i32
// REG-LABEL:   func.func @test_extui_of_trunci_multi_use(
// REG:         arith.trunci %arg0 : i32 to i8
// REG:         arith.extui %{{.*}} : i8 to i32
// REG:         arith.extsi %{{.*}} : i8 to i32
func.func @test_extui_of_trunci_multi_use(%arg0: i32) -> (i32, i32) {
  %0 = arith.trunci %arg0 : i32 to i8
  %1 = arith.extui %0 : i8 to i32
  %2 = arith.extsi %0 : i8 to i32
  return %1, %2 : i32, i32
}

// An eq comparison of a narrowed value widens the materialized i8 back through
// FP16; the materialization already carries the exact low-bit pattern.
// ARCH-LABEL: func.func @test_cmp_eq_of_trunci(
// ARCH-NOT:   arith.trunci
// ARCH:       %[[LOW:.*]] = arith.andi %arg0, %{{.*}} : i32
// ARCH:       %[[HALF:.*]] = arith.sitofp %[[LOW]] : i32 to f16
// ARCH:       %[[BYTE:.*]] = arith.fptosi %[[HALF]] : f16 to i8
// ARCH:       %[[FP:.*]] = arith.sitofp %[[BYTE]] : i8 to f16
// ARCH:       %[[EXT:.*]] = arith.fptosi %[[FP]] : f16 to i32
// ARCH:       arith.cmpi eq, %[[EXT]], %c-1_i32 : i32
// REG-LABEL:   func.func @test_cmp_eq_of_trunci(
// REG:         arith.trunci %arg0 : i32 to i8
// REG:         arith.cmpi eq, %{{.*}}, %c-1_i8 : i8
func.func @test_cmp_eq_of_trunci(%arg0: i32) -> i1 {
  %c-1_i8 = arith.constant -1 : i8
  %0 = arith.trunci %arg0 : i32 to i8
  %1 = arith.cmpi eq, %0, %c-1_i8 : i8
  return %1 : i1
}

// A bare truncation to i8 masks the low 8 bits, bridges through FP16 (exact on
// [0, 255]), and narrows with saturation off (pinned by CastToPyptoPattern).
// CHECK-LABEL: func.func @test_trunc_i32_to_i8(
// CHECK-NOT:   arith.trunci
// CHECK:       %[[MASK:.*]] = arith.constant 255 : i32
// CHECK:       %[[LOW:.*]] = arith.andi %arg0, %[[MASK]] : i32
// CHECK:       %[[HALF:.*]] = arith.sitofp %[[LOW]] : i32 to f16
// CHECK:       %[[OUT:.*]] = arith.fptosi %[[HALF]] : f16 to i8
// CHECK:       return %[[OUT]] : i8
// ARCH-LABEL: func.func @test_trunc_i32_to_i8(
// ARCH-NOT:   arith.trunci
// ARCH:       %[[MASK:.*]] = arith.constant 255 : i32
// ARCH:       %[[LOW:.*]] = arith.andi %arg0, %[[MASK]] : i32
// ARCH:       %[[HALF:.*]] = arith.sitofp %[[LOW]] : i32 to f16
// ARCH:       %[[OUT:.*]] = arith.fptosi %[[HALF]] : f16 to i8
// ARCH:       return %[[OUT]] : i8
// Reg-based targets keep the native truncation untouched.
// REG-LABEL:   func.func @test_trunc_i32_to_i8(
// REG:         arith.trunci %arg0 : i32 to i8
// REG:         return %{{.*}} : i8
func.func @test_trunc_i32_to_i8(%arg0: i32) -> i8 {
  %0 = arith.trunci %arg0 : i32 to i8
  return %0 : i8
}
