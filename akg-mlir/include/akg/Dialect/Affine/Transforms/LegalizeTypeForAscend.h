/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef AKG_DIALECT_AFFINE_TRANSFORMS_LEGALIZETYPEFORASCEND_H_
#define AKG_DIALECT_AFFINE_TRANSFORMS_LEGALIZETYPEFORASCEND_H_

#include <memory>
#include <string>
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {

/// `allowIntCmp` relaxes the i32/i64 cmpi guard for pipelines whose backend
/// lowers tile integer comparisons natively (emitpypto).
std::unique_ptr<OperationPass<func::FuncOp>> createLegalizeTypeForAscendPass(bool enableI64ToI32 = false,
                                                                             bool allowIntCmp = false,
                                                                             const std::string &arch = "");

}  // namespace mlir

#endif  // AKG_DIALECT_AFFINE_TRANSFORMS_LEGALIZETYPEFORASCEND_H_
