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

#include "akg/Dialect/NPUVector/Transforms/LegalizeComparisonBroadcast.h"

#include "akg/Dialect/NPUVector/IR/NPUVector.h"
#include "akg/Dialect/NPUVector/Passes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace npuvector {
#define GEN_PASS_DECL_LEGALIZENPUVECTORCOMPARISONBROADCAST
#define GEN_PASS_DEF_LEGALIZENPUVECTORCOMPARISONBROADCAST
#include "akg/Dialect/NPUVector/Passes.h.inc"

namespace {

/// Broadcasts one comparison operand onto the broadcast's result shape.
/// A scalar broadcast re-broadcasts its scalar directly — the conversion
/// fuses the scalar back into the comparison. An INT8 tile lifts through an
/// FP16 carrier instead: INT8 has no expand on A2/A3, and FP16 holds every
/// INT8 value exactly, so the cast back restores the original bits.
static Value broadcastComparisonOperand(BroadcastOp op, Value operand, NPUVectorType resultType,
                                        PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  if (auto broadcast = operand.getDefiningOp<BroadcastOp>()) {
    if (!isa<NPUVectorType>(broadcast.getSource().getType())) {
      Value scalar = broadcast.getSource();
      return rewriter.create<BroadcastOp>(loc, resultType.clone(resultType.getShape(), scalar.getType()), scalar,
                                          op.getDynamicSizes(), op.getMaxSizes());
    }
  }
  auto sourceType = cast<NPUVectorType>(operand.getType());
  Type elemType = sourceType.getElementType();
  auto intType = dyn_cast<IntegerType>(elemType);
  if (!intType || intType.getWidth() != 8) {
    return rewriter.create<BroadcastOp>(loc, resultType.clone(resultType.getShape(), elemType), operand,
                                        op.getDynamicSizes(), op.getMaxSizes(), op.getDimension());
  }
  bool isUnsigned = intType.isUnsigned();
  Type f16Type = rewriter.getF16Type();
  Value lanes;
  if (isUnsigned) {
    lanes = rewriter.create<UIToFPOp>(loc, sourceType.clone(sourceType.getShape(), f16Type), operand);
  } else {
    lanes = rewriter.create<SIToFPOp>(loc, sourceType.clone(sourceType.getShape(), f16Type), operand);
  }
  Value lifted = rewriter.create<BroadcastOp>(loc, resultType.clone(resultType.getShape(), f16Type), lanes,
                                              op.getDynamicSizes(), op.getMaxSizes(), op.getDimension());
  if (isUnsigned) {
    return rewriter.create<FPToUIOp>(loc, resultType.clone(resultType.getShape(), elemType), lifted);
  }
  return rewriter.create<FPToSIOp>(loc, resultType.clone(resultType.getShape(), elemType), lifted);
}

class ComparisonBroadcastPattern : public OpRewritePattern<BroadcastOp> {
 public:
  using OpRewritePattern<BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BroadcastOp op, PatternRewriter &rewriter) const override {
    Operation *cmp = op.getSource().getDefiningOp();
    if (!cmp || (!isa<CmpIOp, CmpFOp>(cmp))) {
      return failure();
    }
    auto resultType = dyn_cast<NPUVectorType>(op.getResult().getType());
    if (!resultType || cmp->getNumOperands() != 2) {
      return failure();
    }

    SmallVector<Value> operands;
    operands.reserve(2);
    for (Value operand : cmp->getOperands()) {
      // An operand already carrying the result shape needs no broadcast; the
      // comparison operands otherwise share the source shape, so the
      // broadcast's sizes and dimension mapping apply to them unchanged.
      auto sourceType = dyn_cast<NPUVectorType>(operand.getType());
      if (sourceType && sourceType.getShape() == resultType.getShape()) {
        operands.push_back(operand);
        continue;
      }
      operands.push_back(broadcastComparisonOperand(op, operand, resultType, rewriter));
    }

    Operation *newCmp = rewriter.clone(*cmp);
    newCmp->setOperands(operands);
    newCmp->getResult(0).setType(resultType.clone(resultType.getShape(), rewriter.getI1Type()));
    rewriter.replaceOp(op, newCmp->getResult(0));
    return success();
  }
};

class LegalizeComparisonBroadcastPass
    : public impl::LegalizeNPUVectorComparisonBroadcastBase<LegalizeComparisonBroadcastPass> {
 public:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ComparisonBroadcastPattern>(&getContext(), PatternBenefit(3));
    GreedyRewriteConfig config;
    config.useTopDownTraversal = true;
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};
}  // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createLegalizeComparisonBroadcastPass() {
  return std::make_unique<LegalizeComparisonBroadcastPass>();
}
}  // namespace npuvector
}  // namespace mlir
