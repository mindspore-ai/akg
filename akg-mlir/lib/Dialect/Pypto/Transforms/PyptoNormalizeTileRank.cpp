/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "akg/Dialect/Pypto/Transforms/PyptoNormalizeTileRank.h"

#include "akg/Dialect/Pypto/IR/PyptoOps.h"
#include "akg/Dialect/Pypto/IR/PyptoTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
#define GEN_PASS_DEF_PYPTONORMALIZETILERANK
#include "akg/Dialect/Pypto/Passes.h.inc"
namespace {

using pypto::TileType;

static TileType promoteTileType(TileType type) {
  if (type.getRank() != 1) return type;
  SmallVector<int64_t> shape{1, type.getShape().front()};
  return TileType::get(type.getElementType(), shape);
}

static bool isRankOneTile(Value value) {
  auto type = dyn_cast<TileType>(value.getType());
  return type && type.getRank() == 1;
}

static bool hasRankOneTile(Operation *op) {
  return llvm::any_of(op->getOperands(), [](Value value) { return isRankOneTile(value); }) ||
         llvm::any_of(op->getResults(), [](Value value) { return isRankOneTile(value); });
}

static bool hasTileAboveRankTwo(Operation *op) {
  auto hasHighRank = [](Value value) {
    auto type = dyn_cast<TileType>(value.getType());
    return type && type.getRank() > 2;
  };
  return llvm::any_of(op->getOperands(), hasHighRank) || llvm::any_of(op->getResults(), hasHighRank);
}

static void promoteResultTypes(Operation *op) {
  for (Value result : op->getResults()) {
    auto type = dyn_cast<TileType>(result.getType());
    if (type && type.getRank() == 1) {
      result.setType(promoteTileType(type));
    }
  }
}

static void promoteTileOperands(Operation *op) {
  OpBuilder builder(op);
  builder.setInsertionPoint(op);
  for (OpOperand &operand : op->getOpOperands()) {
    if (!isRankOneTile(operand.get())) continue;
    auto type = cast<TileType>(operand.get().getType());
    auto promoted = promoteTileType(type);
    // A leading singleton preserves the valid region through reshape inference.
    // Explicit extents would emit an additional slice and intersect that region again.
    auto reshape = builder.create<pypto::ReshapeOp>(op->getLoc(), promoted, operand.get(), ValueRange{}, ValueRange{});
    operand.set(reshape.getResult());
  }
}

// Fold select((select(mask, zeros, one) == one), a, b) to select(mask, b, a).
// Keeping the packed mask avoids allocating an integer lane for each predicate.
static void foldInvertedSelect(pypto::SelectOp select) {
  using Pred = pypto::CmpPredicate;
  auto cmp = select.getCondition().getDefiningOp<pypto::CmpOp>();
  if (!cmp || cmp.getPredicate() != Pred::eq || !isRankOneTile(cmp.getResult())) return;
  auto lanes = cmp.getLhs().getDefiningOp<pypto::SelectOp>();
  if (!lanes || lanes.getFalseValue() != cmp.getRhs()) return;
  auto one = cmp.getRhs().getDefiningOp<pypto::ConstantOp>();
  if (!one || !one.getType().isInteger(32) || one.getValue() != "1") return;
  Value zeros = lanes.getTrueValue();
  while (auto view = zeros.getDefiningOp<pypto::ReshapeOp>()) zeros = view.getSource();
  auto full = zeros.getDefiningOp<pypto::TileFullOp>();
  if (!full || full.getValue() != "0") return;

  Value onTrue = select.getTrueValue();
  select.getConditionMutable().assign(lanes.getCondition());
  select.getTrueValueMutable().assign(select.getFalseValue());
  select.getFalseValueMutable().assign(onTrue);
  if (cmp->use_empty()) cmp.erase();
  if (lanes->use_empty()) lanes.erase();
}

struct PyptoNormalizeTileRankPass : impl::PyptoNormalizeTileRankBase<PyptoNormalizeTileRankPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<pypto::PyptoDialect>();
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    func.walk([](pypto::SelectOp select) { foldInvertedSelect(select); });

    func.walk([](Operation *op) {
      if (!isa_and_nonnull<pypto::PyptoDialect>(op->getDialect())) {
        return;
      }
      if (isa<pypto::LoadOp, pypto::StoreOp, pypto::ReshapeOp, pypto::SliceOp, pypto::TileFullOp,
              pypto::CreateTileOp, pypto::AssignOp, pypto::ReductionOp>(op)) {
        return;
      }
      if (!hasRankOneTile(op) || hasTileAboveRankTwo(op)) {
        return;
      }

      promoteTileOperands(op);
      promoteResultTypes(op);
    });
  }
};

}  // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createPyptoNormalizeTileRankPass() {
  return std::make_unique<PyptoNormalizeTileRankPass>();
}

}  // namespace mlir
