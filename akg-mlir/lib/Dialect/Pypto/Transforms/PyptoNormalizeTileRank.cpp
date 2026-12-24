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

static bool preservesOperandRank(Operation *op) {
  if (auto slice = dyn_cast<pypto::SliceOp>(op)) return slice.getWindow().size() != 1;
  return isa<pypto::LoadOp, pypto::ReshapeOp, pypto::TileFullOp, pypto::AssembleOp,
             pypto::CreateTileOp, pypto::AssignOp, pypto::ReductionOp>(op);
}

static void promoteResultTypes(Operation *op) {
  for (Value result : op->getResults()) {
    auto type = dyn_cast<TileType>(result.getType());
    if (type && type.getRank() == 1) {
      result.setType(promoteTileType(type));
      for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
        if (!preservesOperandRank(use.getOwner())) continue;
        OpBuilder builder(use.getOwner());
        auto view = builder.create<pypto::ReshapeOp>(use.getOwner()->getLoc(), type, result, ValueRange{},
                                                    ValueRange{});
        use.set(view.getResult());
      }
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
    // Explicit extents change the lowering path for broadcast consumers.
    auto reshape = builder.create<pypto::ReshapeOp>(op->getLoc(), promoted, operand.get(), ValueRange{}, ValueRange{});
    operand.set(reshape.getResult());
  }
}

static void normalizeSlice(pypto::SliceOp slice) {
  if (slice.getWindow().size() != 1 || !isa<TileType>(slice.getSource().getType())) return;
  promoteTileOperands(slice);
  OpBuilder builder(slice);
  Value zero = builder.create<arith::ConstantIndexOp>(slice.getLoc(), 0);
  slice.getOffsetsMutable().assign(ValueRange{zero, slice.getOffsets().front()});
  slice.setWindowAttr(builder.getDenseI64ArrayAttr({1, slice.getWindow().front()}));
  if (auto dropped = slice.getDropDims(); dropped && !dropped->empty()) {
    // A scalar slice drops both the new row axis and the original unit axis.
    slice.setDropDimsAttr(builder.getDenseI64ArrayAttr({0, 1}));
  } else {
    promoteResultTypes(slice);
  }
}

static Type flattenDestinationType(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || shaped.getRank() < 1) return {};

  if (shaped.getRank() == 2) return {};

  int64_t rows = 1;
  for (int64_t dim : shaped.getShape().drop_back()) {
    if (ShapedType::isDynamic(dim)) return {};
    rows *= dim;
  }

  SmallVector<int64_t> shape{rows, shaped.getShape().back()};
  if (auto memref = dyn_cast<MemRefType>(type)) {
    return MemRefType::get(shape, memref.getElementType(), memref.getLayout(), memref.getMemorySpace());
  }
  if (auto tensor = dyn_cast<RankedTensorType>(type)) {
    return RankedTensorType::get(shape, tensor.getElementType(), tensor.getEncoding());
  }
  return {};
}

// A tile whose leading axes are all unit dims addresses a single row of its
// buffer; the extra axes only restore the source rank (rank-reduced accesses).
static bool hasLeadingUnitAxes(TileType tile) {
  return tile.getRank() > 2 && llvm::all_of(tile.getShape().drop_back(), [](int64_t dim) { return dim == 1; });
}

static bool isColumnTileForHighRankDestination(TileType tile, ShapedType destination) {
  return tile.getRank() == 2 && tile.getShape()[1] == 1 && destination.getRank() > 2;
}

// Views a >2-D buffer as the row-major [R0*...*Rn-1, N] shape its single-row
// accesses address. The view sits next to the buffer's definition so a tensor
// reshape never lands inside the spmd scope, where it would be a tile op.
static Value flattenBufferView(Operation *user, Value buffer, Type flattenedType) {
  OpBuilder builder(user);
  if (Operation *definition = buffer.getDefiningOp()) {
    builder.setInsertionPointAfter(definition);
  } else if (auto func = user->getParentOfType<func::FuncOp>()) {
    builder.setInsertionPointToStart(&func.getBody().front());
  }
  return builder.create<pypto::ReshapeOp>(user->getLoc(), flattenedType, buffer, ValueRange{}, ValueRange{})
      .getResult();
}

// Collapses the leading offsets of a >2-D access into the row index of the
// buffer's flattened view: i0*R1*...*Rn-1 + ... + i(n-1).
static Value linearizeLeadingOffsets(OpBuilder &builder, Location loc, ValueRange offsets,
                                     ArrayRef<int64_t> shape) {
  Value linear = builder.create<arith::ConstantIndexOp>(loc, 0);
  for (size_t i = 0; i + 1 < shape.size(); ++i) {
    if (i != 0) {
      linear = builder.create<arith::MulIOp>(loc, linear, builder.create<arith::ConstantIndexOp>(loc, shape[i]));
    }
    linear = builder.create<arith::AddIOp>(loc, linear, offsets[i]);
  }
  return linear;
}

static void flattenStoreDestination(pypto::StoreOp store, OpBuilder &builder, Value &destination,
                                    SmallVectorImpl<Value> &offsets, ShapedType destinationShape,
                                    Type destinationType) {
  destination = flattenBufferView(store, destination, destinationType);

  Value row = linearizeLeadingOffsets(builder, store.getLoc(), offsets, destinationShape.getShape());
  Value last = offsets.back();
  offsets.clear();
  offsets.push_back(row);
  offsets.push_back(last);
}

static Value normalizeStoreValue(pypto::StoreOp store, OpBuilder &builder, TileType tile, ShapedType destinationShape,
                                 bool columnTileToHighRankDestination) {
  Value value = store.getValue();
  bool columnTileForScalarB64 = tile.getElementType().isInteger(64) && destinationShape.hasStaticShape() &&
                                destinationShape.getNumElements() == 1;
  if (columnTileForScalarB64) {
    SmallVector<int64_t> columnShape{tile.getNumElements(), 1};
    auto storeTileType = TileType::get(tile.getElementType(), columnShape);
    return builder.create<pypto::ReshapeOp>(store.getLoc(), storeTileType, value, ValueRange{}, ValueRange{})
        .getResult();
  }
  bool needsRowTile = tile.getRank() == 1 ||
                      (tile.getRank() == 2 && destinationShape.getRank() == 1 && tile.getShape()[1] == 1);
  if (needsRowTile) {
    SmallVector<int64_t> rowShape{1, tile.getNumElements()};
    auto storeTileType = TileType::get(tile.getElementType(), rowShape);
    return builder.create<pypto::ReshapeOp>(store.getLoc(), storeTileType, value, ValueRange{}, ValueRange{})
        .getResult();
  }
  if (columnTileToHighRankDestination) {
    Value one = builder.create<arith::ConstantIndexOp>(store.getLoc(), 1);
    return builder.create<pypto::ReshapeOp>(store.getLoc(), tile, value, ValueRange{}, ValueRange{one, one})
        .getResult();
  }
  return value;
}

// A read of one row of a >2-D buffer carries the source rank on its tile as
// leading unit axes ([1, ..., 1, N]), a shape no 2-D op accepts. Address the
// buffer's flattened view instead so the tile is [1, N] from the start; the
// per-dimension allocation bounds and valid extents drop the unit axes too.
static void normalizeLoad(pypto::LoadOp load) {
  auto tile = dyn_cast<TileType>(load.getResult().getType());
  auto source = dyn_cast<ShapedType>(load.getSource().getType());
  if (!tile || !source || source.getRank() <= 2 || tile.getRank() < 2) return;
  if (tile.getRank() > 2 ? !hasLeadingUnitAxes(tile) : tile.getShape().front() != 1) return;
  Type sourceType = flattenDestinationType(load.getSource().getType());
  if (!sourceType) return;

  OpBuilder builder(load);
  Value row = linearizeLeadingOffsets(builder, load.getLoc(), load.getOffsets(), source.getShape());
  Value last = load.getOffsets().back();
  load.getSourceMutable().set(flattenBufferView(load, load.getSource(), sourceType));
  load.getOffsetsMutable().assign(ValueRange{row, last});
  if (!load.getPaddedShapes().empty()) {
    // Copy before assigning: the segment update compacts the operand list in
    // place, which would corrupt a view into the old storage.
    load.getPaddedShapesMutable().assign(llvm::to_vector<2>(ValueRange(load.getPaddedShapes()).take_back(2)));
    load.getValidExtentsMutable().assign(llvm::to_vector<2>(ValueRange(load.getValidExtents()).take_back(2)));
  }

  TileType rowType = TileType::get(tile.getElementType(), {1, tile.getShape().back()});
  Value result = load.getResult();
  result.setType(rowType);
  if (tile.getRank() == 2) return;
  // Views re-shape the tile anyway; other users keep the source-rank tile.
  for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
    Operation *user = use.getOwner();
    if (isa<pypto::ReshapeOp, pypto::StoreOp>(user)) continue;
    OpBuilder userBuilder(user);
    use.set(userBuilder.create<pypto::ReshapeOp>(user->getLoc(), tile, result, ValueRange{}, ValueRange{}));
  }
}

static void normalizeStore(pypto::StoreOp store) {
  auto tile = dyn_cast<TileType>(store.getValue().getType());
  if (!tile || tile.getRank() == 0 || (tile.getRank() > 2 && !hasLeadingUnitAxes(tile))) return;

  OpBuilder builder(store);
  Value destination = store.getDest();
  SmallVector<Value> offsets(store.getOffsets().begin(), store.getOffsets().end());
  auto destinationShape = dyn_cast<ShapedType>(destination.getType());
  if (!destinationShape) return;

  if (tile.getRank() > 2) {
    TileType rowType = TileType::get(tile.getElementType(), {1, tile.getShape().back()});
    // A store view ([N] -> [1, ..., 1, N]) names the live region for the
    // store. Narrowing the view itself keeps its window-carrying slice 2-D.
    auto view = store.getValue().getDefiningOp<pypto::ReshapeOp>();
    if (view && llvm::all_of(view->getUsers(), [](Operation *user) { return isa<pypto::StoreOp>(user); })) {
      view.getResult().setType(rowType);
      if (!view.getValidExtents().empty()) {
        view.getValidExtentsMutable().assign(llvm::to_vector<2>(ValueRange(view.getValidExtents()).take_back(2)));
      }
      if (!view.getExtents().empty()) {
        view.getExtentsMutable().assign(llvm::to_vector<2>(ValueRange(view.getExtents()).take_back(2)));
      }
    } else {
      store.getValueMutable().set(
          builder.create<pypto::ReshapeOp>(store.getLoc(), rowType, store.getValue(), ValueRange{}, ValueRange{}));
    }
    tile = rowType;
  }

  bool columnTileToHighRankDestination = isColumnTileForHighRankDestination(tile, destinationShape);
  bool needsFlattenedDestination = destinationShape.getRank() != 2;
  if (needsFlattenedDestination) {
    Type destinationType = flattenDestinationType(destination.getType());
    if (!destinationType) return;
    flattenStoreDestination(store, builder, destination, offsets, destinationShape, destinationType);
  }

  Value value = normalizeStoreValue(store, builder, tile, destinationShape, columnTileToHighRankDestination);
  if (destinationShape.getRank() == 2 && offsets.size() == 1) {
    Value zero = builder.create<arith::ConstantIndexOp>(store.getLoc(), 0);
    offsets.insert(offsets.begin(), zero);
  }

  SmallVector<Value> operands{value, destination};
  llvm::append_range(operands, offsets);
  store->setOperands(operands);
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
      if (auto store = dyn_cast<pypto::StoreOp>(op)) {
        normalizeStore(store);
        return;
      }
      if (auto load = dyn_cast<pypto::LoadOp>(op)) {
        normalizeLoad(load);
        return;
      }
      if (auto slice = dyn_cast<pypto::SliceOp>(op)) {
        normalizeSlice(slice);
        return;
      }
      if (preservesOperandRank(op)) {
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
