/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include "akg/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir {
#define GEN_PASS_DECL_COPYRETURNEDFUNCARGS
#define GEN_PASS_DEF_COPYRETURNEDFUNCARGS
#include "akg/Dialect/Linalg/Passes.h.inc"
}  // namespace mlir

namespace mlir {

namespace {
class CopyReturnedFuncArgs : public impl::CopyReturnedFuncArgsBase<CopyReturnedFuncArgs> {
  /// Materialize a returned splat constant as `tensor.empty` + `linalg.fill`, so the
  /// function writes into a temporary buffer that the later out-parameter rewrite can
  /// alias. Otherwise bufferize turns the constant into a read-only global and the
  /// kernel ends up without any store.
  Value createFillForReturnedConstant(OpBuilder &b, Location loc, arith::ConstantOp cst) {
    auto shaped = dyn_cast<ShapedType>(cst.getType());
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    if (!shaped || !shaped.hasStaticShape() || !dense || !dense.isSplat()) {
      return cst;
    }
    auto rankedTy = cast<RankedTensorType>(shaped);
    Value empty = b.create<tensor::EmptyOp>(loc, rankedTy, ValueRange{});
    Value scalar = b.create<arith::ConstantOp>(loc, dense.getSplatValue<TypedAttr>());
    return b.create<linalg::FillOp>(loc, ValueRange{scalar}, ValueRange{empty}).getResult(0);
  }

  /// Returns the tensor a view op looks at, or nullptr when `def` is not a view.
  /// The tensor dialect does not implement ViewLikeOpInterface, so its reshape
  /// and slice ops are handled explicitly.
  static Value viewSource(Operation *def) {
    if (auto view = dyn_cast<ViewLikeOpInterface>(def)) {
      return view.getViewSource();
    }
    return TypeSwitch<Operation *, Value>(def)
        .Case<tensor::CollapseShapeOp, tensor::ExpandShapeOp>([](auto op) { return op.getSrc(); })
        .Case<tensor::ExtractSliceOp>([](auto op) { return op.getSource(); })
        .Case<tensor::InsertSliceOp>([](auto op) { return op.getDest(); })
        .Default([](Operation *) { return Value(); });
  }

  /// Follows the chain of view ops (collapse/expand shape, extract/insert slice,
  /// ...) to the tensor that physically backs `v`. Returns `v` itself when it is
  /// not a view.
  static Value viewRoot(Value v) {
    while (Operation *def = v.getDefiningOp()) {
      Value src = viewSource(def);
      if (!src || src == v) {
        return v;
      }
      v = src;
    }
    return v;
  }

  /// Insert `tensor.empty` + `linalg.copy` / `memref.alloc` + `linalg.copy` before
  /// `func.return` when an operand is a function block argument.
  Value createCopyForReturnedArg(OpBuilder &b, Location loc, Value src) {
    if (auto rankedTy = dyn_cast<RankedTensorType>(src.getType())) {
      SmallVector<Value> dynamicSizes;
      for (unsigned i = 0; i < rankedTy.getRank(); ++i) {
        if (rankedTy.isDynamicDim(i)) {
          dynamicSizes.push_back(b.create<tensor::DimOp>(loc, src, i));
        }
      }
      Value empty = b.create<tensor::EmptyOp>(loc, rankedTy, dynamicSizes);
      return b.create<linalg::CopyOp>(loc, rankedTy, src, empty, ArrayRef<NamedAttribute>{}).getResult(0);
    }
    if (auto memTy = dyn_cast<MemRefType>(src.getType())) {
      SmallVector<Value> sizes;
      for (unsigned i = 0; i < memTy.getRank(); ++i) {
        if (memTy.isDynamicDim(i)) {
          sizes.push_back(b.create<memref::DimOp>(loc, src, i));
        }
      }
      Value alloc = b.create<memref::AllocOp>(loc, memTy, sizes);
      b.create<linalg::CopyOp>(loc, src, alloc);
      return alloc;
    }
    return src;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    SmallVector<func::ReturnOp> returns;
    func.walk([&returns](func::ReturnOp ret) { returns.push_back(ret); });

    for (func::ReturnOp ret : returns) {
      OpBuilder b(ret);
      SmallVector<Value> newOperands;
      newOperands.reserve(ret.getNumOperands());
      bool changed = false;

      for (Value v : ret.getOperands()) {
        if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
          Value fill = createFillForReturnedConstant(b, ret.getLoc(), cst);
          if (fill != v) {
            newOperands.push_back(fill);
            changed = true;
            continue;
          }
        }
        // A returned value that is, or is a view of, a function argument, or
        // whose buffer already backs an earlier returned value, cannot be
        // aliased to an output of its own by the later out-parameter rewrite:
        // the argument is an input, and two results on one buffer can be
        // aliased to one output only. Give every such value its own copy so
        // each returned value is backed by a separate alloc.
        Value root = viewRoot(v);
        bool aliasesReturnedBuffer =
            !isa<BlockArgument>(root) &&
            llvm::any_of(newOperands, [&](Value seen) { return viewRoot(seen) == root; });

        if (isa<BlockArgument>(root) || aliasesReturnedBuffer) {
          Value copy = createCopyForReturnedArg(b, ret.getLoc(), v);
          newOperands.push_back(copy);
          changed = true;
          continue;
        }
        newOperands.push_back(v);
      }

      if (!changed) {
        continue;
      }
      b.create<func::ReturnOp>(ret.getLoc(), newOperands);
      ret.erase();
    }
  }
};
}  // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createCopyReturnedFuncArgsPass() {
  return std::make_unique<CopyReturnedFuncArgs>();
}
}  // namespace mlir
