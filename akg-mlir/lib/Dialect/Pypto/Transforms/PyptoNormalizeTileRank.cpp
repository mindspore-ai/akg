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

#include "akg/Dialect/Pypto/Passes.h"

#include "akg/Dialect/Pypto/IR/PyptoOps.h"
#include "akg/Dialect/Pypto/IR/PyptoTypes.h"
#include "akg/Utils/AnalysisForNpu.hpp"
#include "mlir/Dialect/Arith/IR/Arith.h"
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

// Materialize at the use so main and tail TSELs can reuse the literal tile.
static void materializeSelectLiteral(pypto::SelectOp select) {
  auto literal = select.getFalseValue().getDefiningOp<pypto::ConstantOp>();
  if (!literal) return;
  auto tile = cast<TileType>(select.getResult().getType());
  Type element = tile.getElementType();
  if (select.getTrueValue().getType() != tile || literal.getType() != element ||
      !(element.isF32() || element.isInteger(32)) || tile.getShape().back() <= 0)
    return;

  // Match the data window on padded tails and reduced rows.
  auto width = pypto::getTileValidWidth(select.getTrueValue(), tile.getShape().back());
  if (failed(width)) return;
  OpBuilder builder(select);
  auto loc = select.getLoc();
  Value full = builder.create<pypto::TileFullOp>(loc, tile, literal.getValueAttr(), ValueRange{});
  auto constant = *width ? width->getDefiningOp<arith::ConstantIndexOp>() : nullptr;
  if (*width && (!constant || constant.value() != tile.getShape().back())) {
    Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
    full = builder.create<pypto::ReshapeOp>(loc, tile, full, ValueRange{}, ValueRange{one, *width});
  }
  select.getFalseValueMutable().assign(full);
  if (literal->use_empty()) literal.erase();
}

struct PyptoNormalizeTileRankPass : impl::PyptoNormalizeTileRankBase<PyptoNormalizeTileRankPass> {
  explicit PyptoNormalizeTileRankPass(const std::string &arch) : config(akg::findHardwareConfig(arch)) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<pypto::PyptoDialect, arith::ArithDialect>();
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    func.walk([](pypto::SelectOp select) { foldInvertedSelect(select); });

    const bool materialize = config && !config->isRegBasedArch;
    func.walk([materialize](Operation *op) {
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

      // Test the original result rank before promotion.
      auto select = dyn_cast<pypto::SelectOp>(op);
      const bool promotedSelect = materialize && select && isRankOneTile(select.getResult());
      promoteTileOperands(op);
      promoteResultTypes(op);
      if (promotedSelect) materializeSelectLiteral(select);
    });
  }

 private:
  const akg::HardwareConfig *config;
};

}  // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createPyptoNormalizeTileRankPass(const std::string &arch) {
  return std::make_unique<PyptoNormalizeTileRankPass>(arch);
}

}  // namespace mlir
