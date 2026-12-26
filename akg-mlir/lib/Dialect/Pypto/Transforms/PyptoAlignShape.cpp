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
#include <iterator>
#include <limits>
#include <optional>
#include "mlir/IR/Matchers.h"
#include "llvm/Support/raw_ostream.h"

#include "akg/Dialect/Pypto/Passes.h"
#include "akg/Dialect/Pypto/IR/PyptoOps.h"
#include "akg/Utils/AnalysisForNpu.hpp"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
#define GEN_PASS_DEF_PYPTOALIGNSHAPE
#include "akg/Dialect/Pypto/Passes.h.inc"
namespace {
using Shape = SmallVector<int64_t>;
using Shapes = DenseMap<Value, Shape>;

static bool isSameShapeOp(Operation *op) {
  return isa<pypto::AddOp, pypto::SubOp, pypto::MulOp, pypto::DivOp, pypto::FmodOp, pypto::AndOp, pypto::OrOp,
             pypto::XorOp, pypto::ShlOp, pypto::ShrOp, pypto::MaximumOp, pypto::MinimumOp, pypto::MaximumsOp,
             pypto::MinimumsOp, pypto::CastOp, pypto::AbsOp, pypto::ExpOp, pypto::LogOp, pypto::SqrtOp, pypto::RsqrtOp,
             pypto::ReinterpretViewOp, pypto::RecipOp, pypto::NegOp, pypto::SinOp, pypto::CosOp, pypto::CmpOp,
             pypto::SelectOp>(op);
}

using pypto::ReduceAxis;
using pypto::TileType;

using akg::pto::allocationUnit;

// The row/col expand families: the arithmetic members plus the pure
// `pypto.row_expand`/`pypto.col_expand` broadcasts. Every member keeps the
// tile operand's shape and valid window; only the arithmetic members accept
// the packed single-row carrier a widened coefficient column produces.
static bool isRowExpandFamily(Operation *op) {
  return isa<pypto::RowExpandOp, pypto::RowExpandAddOp, pypto::RowExpandSubOp, pypto::RowExpandMulOp,
             pypto::RowExpandDivOp>(op);
}

static bool isColExpandFamily(Operation *op) {
  return isa<pypto::ColExpandOp, pypto::ColExpandAddOp, pypto::ColExpandSubOp, pypto::ColExpandMulOp,
             pypto::ColExpandDivOp>(op);
}

static bool isExpandFamily(Operation *op) { return isRowExpandFamily(op) || isColExpandFamily(op); }

Value validExtentsSource(Operation *op) {
  if (auto view = dyn_cast_or_null<pypto::ReshapeOp>(op)) return view.getSource();
  if (isExpandFamily(op)) return op->getOperand(0);
  if (auto select = dyn_cast_or_null<pypto::SelectOp>(op))
    return isa<TileType>(select.getTrueValue().getType()) ? select.getTrueValue() : select.getFalseValue();
  if (op && isSameShapeOp(op)) {
    auto tile = llvm::find_if(op->getOperands(), [](Value operand) { return isa<TileType>(operand.getType()); });
    if (tile != op->operand_end()) return *tile;
  }
  return {};
}

FailureOr<Value> projectValidWidth(Value value, ValueRange valid, int64_t width, std::optional<unsigned> retained) {
  if (valid.empty()) return Value{};
  auto shape = cast<TileType>(value.getType()).getShape();
  if (shape.size() != valid.size() || shape.size() > 2) return failure();
  unsigned axis = retained.value_or(shape.front() == width ? 0 : 1);
  if (axis >= shape.size() || shape[axis] != width) return failure();
  if (!retained && shape.size() == 2 && shape[1 - axis] != 1) return failure();
  return valid[axis];
}

// Without an explicit reshape mapping, valid extents belong to their defining
// tile. The flattening caller requests that shape to map the window into a row.
ValueRange materializeValidExtents(Value value, ArrayRef<int64_t> *physical = nullptr);

// The live region of a same-shape op is the window any of its tile operands
// carries: the runtime demands equal valid shapes, so an operand naming none
// is a window-less view of the same region. A select's condition never names
// the result's region.
static ValueRange sameShapeOperandWindow(Operation *def, Value source, ArrayRef<int64_t> *physical) {
  if (!isSameShapeOp(def)) return {};
  for (auto [index, operand] : llvm::enumerate(def->getOperands())) {
    if (operand == source || !isa<TileType>(operand.getType())) continue;
    if (index == 0 && isa<pypto::SelectOp>(def)) continue;
    if (auto valid = materializeValidExtents(operand, physical); !valid.empty()) {
      return valid;
    }
  }
  return {};
}

ValueRange materializeValidExtents(Value value, ArrayRef<int64_t> *physical) {
  auto tile = dyn_cast<TileType>(value.getType());
  if (!tile) return {};
  if (physical) *physical = tile.getShape();
  Operation *def = value.getDefiningOp();
  if (auto load = dyn_cast_or_null<pypto::LoadOp>(def)) return load.getValidExtents();
  if (auto view = dyn_cast_or_null<pypto::ReshapeOp>(def)) {
    if (!view.getValidExtents().empty()) return view.getValidExtents();
    if (physical || view.getSource().getType() == value.getType())
      return materializeValidExtents(view.getSource(), physical);
    return {};
  }
  if (auto transpose = dyn_cast_or_null<pypto::TransposeOp>(def)) {
    auto type = dyn_cast<TileType>(value.getType());
    if (!type || !type.hasStaticShape()) return {};
    ValueRange valid = materializeValidExtents(transpose.getSource());
    if (static_cast<int64_t>(valid.size()) != type.getRank()) return {};
    // PL transpose does not carry its source window into the output tile.
    // Keep the physical tile and attach its permuted window for consumers.
    OpBuilder builder(transpose);
    builder.setInsertionPointAfter(transpose);
    SmallVector<Value> permuted(valid.begin(), valid.end());
    std::swap(permuted[transpose.getI()], permuted[transpose.getJ()]);
    auto view = builder.create<pypto::ReshapeOp>(transpose.getLoc(), type, value, ValueRange{}, permuted);
    value.replaceAllUsesExcept(view.getResult(), view.getOperation());
    return view.getValidExtents();
  }
  if (Value source = validExtentsSource(def)) {
    if (auto valid = materializeValidExtents(source, physical); !valid.empty()) {
      return valid;
    }
    return sameShapeOperandWindow(def, source, physical);
  }
  return {};
}

// Returns the static shape carried by a tile or another shaped type, or
// std::nullopt for plain scalars and opaque emitpy tensors. The lowering
// guards the opaque case, so the verifiers skip it.
std::optional<SmallVector<int64_t>> getShapeIfKnown(Type type) {
  if (auto tile = dyn_cast<TileType>(type)) {
    return SmallVector<int64_t>(tile.getShape());
  }
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    return SmallVector<int64_t>(shaped.getShape());
  }
  return std::nullopt;
}

// Returns the element type of a tile or another shaped type, or
// std::nullopt for plain scalars and opaque emitpy tensors.
std::optional<Type> getElementTypeIfKnown(Type type) {
  if (auto tile = dyn_cast<TileType>(type)) {
    return tile.getElementType();
  }
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    return shaped.getElementType();
  }
  return std::nullopt;
}

// Check explicit allocation bounds, not the logical shape of views or
// comparison masks. Runtime bounds are checked by the PyPTO backend.
LogicalResult verifyAllocationAlignment(Operation *op, Type type, ValueRange extents = {}) {
  std::optional<Type> elementType = getElementTypeIfKnown(type);
  if (!elementType || !TileType::isValidElementType(*elementType)) {
    return success();
  }
  int64_t trailing;
  if (!extents.empty()) {
    APInt bound;
    if (!matchPattern(extents.back(), m_ConstantInt(&bound))) {
      return success();
    }
    trailing = bound.getSExtValue();
  } else {
    std::optional<SmallVector<int64_t>> shape = getShapeIfKnown(type);
    if (!shape || shape->empty() || ShapedType::isDynamic(shape->back())) {
      return success();
    }
    trailing = shape->back();
  }
  const int64_t alignedElements = allocationUnit(*elementType);
  if (trailing % alignedElements != 0) {
    return op->emitOpError("allocation trailing dimension must be a multiple of ")
           << alignedElements << " for 32-byte alignment, got " << trailing << " for " << *elementType;
  }
  return success();
}

// Returns the total element count, or std::nullopt when any dimension is
// dynamic.
std::optional<int64_t> getStaticNumElements(ArrayRef<int64_t> shape) {
  int64_t num = 1;
  for (int64_t dim : shape) {
    if (ShapedType::isDynamic(dim)) {
      return std::nullopt;
    }
    num *= dim;
  }
  return num;
}

std::string shapeToString(ArrayRef<int64_t> shape) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "[";
  llvm::interleave(shape, os, ",");
  os << "]";
  os.flush();
  return out;
}

// Checks that every tile-shaped value in `values` shares one static shape.
// Plain scalars (which broadcast) and opaque tensors (whose shape the
// lowering guards) are exempt.
static bool compatibleShape(ArrayRef<int64_t> lhs, ArrayRef<int64_t> rhs) {
  return lhs.size() == rhs.size() && llvm::all_of(llvm::zip(lhs, rhs), [](auto dims) {
    auto [a, b] = dims;
    return a == b || ShapedType::isDynamic(a) || ShapedType::isDynamic(b);
  });
}

LogicalResult verifySameShape(Operation *op, ArrayRef<Value> values) {
  std::optional<SmallVector<int64_t>> expected;
  for (Value value : values) {
    std::optional<SmallVector<int64_t>> shape = getShapeIfKnown(value.getType());
    if (!shape) {
      continue;
    }
    if (!expected) {
      expected = shape;
    } else if (!compatibleShape(*shape, *expected)) {
      return op->emitOpError("tile operands/results must share one shape, got ")
             << shapeToString(*expected) << " and " << shapeToString(*shape);
    } else {
      // A dynamic axis can acquire a known bound from any operand.
      for (auto [bound, dim] : llvm::zip(*expected, *shape))
        if (ShapedType::isDynamic(bound)) bound = dim;
    }
  }
  return success();
}

LogicalResult verifyAlignedSelect(pypto::SelectOp op) {
  return verifySameShape(op, {op.getCondition(), op.getTrueValue(), op.getFalseValue(), op.getResult()});
}

LogicalResult verifyAlignedTileFull(pypto::TileFullOp op) {
  return verifyAllocationAlignment(op, op.getResult().getType(), op.getExtents());
}

LogicalResult verifyAlignedCreateTile(pypto::CreateTileOp op) {
  return verifyAllocationAlignment(op, op.getResult().getType());
}

LogicalResult verifyAlignedReshape(pypto::ReshapeOp op) {
  std::optional<SmallVector<int64_t>> srcShape = getShapeIfKnown(op.getSource().getType());
  std::optional<SmallVector<int64_t>> dstShape = getShapeIfKnown(op.getResult().getType());
  // `extents` names the runtime bound of every result dimension, mirroring
  // `pypto.tile_full`; it is empty for statically shaped results. Dynamic
  // reshapes carry it so the emitpy lowering can spell the `pl.reshape`
  // shape list.
  if (!op.getExtents().empty()) {
    if (!dstShape || dstShape->size() != op.getExtents().size()) {
      return op.emitOpError("extents (") << op.getExtents().size() << ") must be empty or match the result rank ("
                                         << (dstShape ? dstShape->size() : 0) << ")";
    }
  }
  if (!srcShape || !dstShape) {
    return success();
  }
  std::optional<int64_t> srcElems = getStaticNumElements(*srcShape);
  std::optional<int64_t> dstElems = getStaticNumElements(*dstShape);
  if (srcElems && dstElems && *srcElems != *dstElems) {
    return op.emitOpError("reshape must preserve the element count: source ")
           << shapeToString(*srcShape) << " has " << *srcElems << " elements, result " << shapeToString(*dstShape)
           << " has " << *dstElems;
  }
  return success();
}

LogicalResult verifyAlignedTranspose(pypto::TransposeOp op) {
  int64_t i = op.getI();
  int64_t j = op.getJ();
  if (i == j) {
    return op.emitOpError("identity swaps fold away at conversion time; i (")
           << i << ") must differ from j (" << j << ")";
  }
  std::optional<SmallVector<int64_t>> srcShape = getShapeIfKnown(op.getSource().getType());
  if (srcShape) {
    if (i < 0 || i >= static_cast<int64_t>(srcShape->size()) || j < 0 || j >= static_cast<int64_t>(srcShape->size())) {
      return op.emitOpError("axes ") << i << " and " << j << " are out of range for source rank " << srcShape->size();
    }
  }
  std::optional<SmallVector<int64_t>> dstShape = getShapeIfKnown(op.getResult().getType());
  if (srcShape && dstShape) {
    SmallVector<int64_t> expected = *srcShape;
    std::swap(expected[i], expected[j]);
    if (!compatibleShape(expected, *dstShape)) {
      return op.emitOpError("expected result shape ")
             << shapeToString(expected) << " for axes " << i << " and " << j << ", got " << shapeToString(*dstShape);
    }
  }
  return success();
}

LogicalResult verifyAlignedReinterpretView(pypto::ReinterpretViewOp op) {
  std::optional<SmallVector<int64_t>> srcShape = getShapeIfKnown(op.getSource().getType());
  std::optional<SmallVector<int64_t>> dstShape = getShapeIfKnown(op.getResult().getType());
  if (srcShape && dstShape && *srcShape != *dstShape) {
    return op.emitOpError("reinterpret_view must preserve the shape: ")
           << shapeToString(*srcShape) << " vs " << shapeToString(*dstShape);
  }
  std::optional<Type> srcElem = getElementTypeIfKnown(op.getSource().getType());
  std::optional<Type> dstElem = getElementTypeIfKnown(op.getResult().getType());
  if (srcElem && dstElem && srcElem->getIntOrFloatBitWidth() != dstElem->getIntOrFloatBitWidth()) {
    return op.emitOpError("element types must share the bit width: ") << *srcElem << " vs " << *dstElem;
  }
  return success();
}

LogicalResult verifyAlignedReduction(pypto::ReductionOp op) {
  // The vector may be a !pypto.tile or, during the incremental lowering,
  // the source shaped type (vector/npuvector) it was derived from. The
  // scratch may also be an opaque `pl.Tile` produced mid-lowering; shape
  // checks only run when both sides carry a static shape.
  std::optional<SmallVector<int64_t>> vectorShape = getShapeIfKnown(op.getVector().getType());
  if (!vectorShape) {
    return success();
  }
  if (vectorShape->empty()) {
    return op.emitOpError("cannot reduce a rank-0 tile");
  }
  std::optional<SmallVector<int64_t>> scratchShape = getShapeIfKnown(op.getScratch().getType());
  if (scratchShape) {
    if (scratchShape->size() != vectorShape->size()) {
      return op.emitOpError("scratch shape ")
             << shapeToString(*scratchShape) << " must have the vector's rank " << shapeToString(*vectorShape);
    }
    // The runtime requires the scratch to cover the vector in every
    // dimension: a static vector dim must be matched exactly, while a
    // dynamic dim names no element count of its own and the scratch
    // materializes its allocation bound statically.
    for (auto [scratchDim, vectorDim] : llvm::zip(*scratchShape, *vectorShape)) {
      if (ShapedType::isDynamic(vectorDim)) {
        if (ShapedType::isDynamic(scratchDim)) {
          return op.emitOpError("scratch shape ")
                 << shapeToString(*scratchShape) << " must materialize a static bound for the dynamic vector shape "
                 << shapeToString(*vectorShape);
        }
      } else if (ShapedType::isDynamic(scratchDim) || scratchDim < vectorDim) {
        return op.emitOpError("scratch shape ")
               << shapeToString(*scratchShape) << " must cover the vector shape " << shapeToString(*vectorShape);
      }
    }
  }

  std::optional<SmallVector<int64_t>> resultShape = getShapeIfKnown(op.getResult().getType());
  if (!resultShape) {
    return success();
  }
  SmallVector<int64_t> expected(*vectorShape);
  size_t folded = op.getAxis() == ReduceAxis::row ? expected.size() - 1 : 0;
  expected[folded] = 1;
  if (!compatibleShape(*resultShape, expected)) {
    // During the incremental lowering a partial reduction keeps the source
    // lower-rank type instead (the folded axis is dropped); the folded
    // extent is 1, so col-major flat indexing stays equivalent.
    SmallVector<int64_t> lowered(*vectorShape);
    lowered.erase(lowered.begin() + folded);
    if (compatibleShape(*resultShape, lowered)) {
      return success();
    }
    return op.emitOpError("the reduction is keepdim: expected result shape ")
           << shapeToString(expected) << ", got " << shapeToString(*resultShape);
  }
  return success();
}

LogicalResult verifyAlignedLoad(pypto::LoadOp op) {
  return verifyAllocationAlignment(op, op.getResult().getType(), op.getPaddedShapes());
}

static bool compatibleRowCounts(int64_t tileRows, int64_t rowRows, bool singleValidRow) {
  if (tileRows == rowRows || ShapedType::isDynamic(tileRows) || ShapedType::isDynamic(rowRows)) return true;
  return singleValidRow && tileRows == 1 && rowRows > 1;
}

template <typename OpTy>
static LogicalResult verifyAlignedRowExpand(OpTy op, bool singleValidRow = false) {
  std::optional<SmallVector<int64_t>> tileShape = getShapeIfKnown(op.getTile().getType());
  std::optional<SmallVector<int64_t>> rowShape = getShapeIfKnown(op.getRowVec().getType());
  if (tileShape && tileShape->size() < 2) {
    return op.emitOpError("tile must have at least 2 dimensions, got ") << shapeToString(*tileShape);
  }
  if (rowShape && rowShape->size() < 2) {
    return op.emitOpError("row vector must have at least 2 dimensions, got ") << shapeToString(*rowShape);
  }
  if (rowShape && !ShapedType::isDynamic(rowShape->back()) && rowShape->back() != 1) {
    return op.emitOpError("row vector's last dimension must be 1, got ") << shapeToString(*rowShape);
  }
  if (tileShape && rowShape) {
    int64_t tileRows = (*tileShape)[tileShape->size() - 2];
    int64_t rowRows = (*rowShape)[rowShape->size() - 2];
    if (!compatibleRowCounts(tileRows, rowRows, singleValidRow)) {
      return op.emitOpError("row counts must match: tile has ") << tileRows << " rows, row vector has " << rowRows;
    }
  }
  if (failed(verifySameShape(op.getOperation(), {op.getTile(), op.getResult()}))) {
    return failure();
  }
  std::optional<Type> tileElem = getElementTypeIfKnown(op.getTile().getType());
  std::optional<Type> rowElem = getElementTypeIfKnown(op.getRowVec().getType());
  if (tileElem && rowElem && *tileElem != *rowElem) {
    return op.emitOpError("tile and row vector must share one element type");
  }
  return success();
}

template <typename OpTy>
static LogicalResult verifyAlignedColExpand(OpTy op) {
  std::optional<SmallVector<int64_t>> tileShape = getShapeIfKnown(op.getTile().getType());
  std::optional<SmallVector<int64_t>> colShape = getShapeIfKnown(op.getColVec().getType());
  if (tileShape && tileShape->size() < 2) {
    return op.emitOpError("tile must have at least 2 dimensions, got ") << shapeToString(*tileShape);
  }
  if (colShape && colShape->size() < 2) {
    return op.emitOpError("column vector must have at least 2 dimensions, got ") << shapeToString(*colShape);
  }
  if (colShape && !ShapedType::isDynamic((*colShape)[colShape->size() - 2]) && (*colShape)[colShape->size() - 2] != 1) {
    return op.emitOpError("column vector's second-to-last dimension must be 1, got ") << shapeToString(*colShape);
  }
  if (tileShape && colShape) {
    int64_t tileCols = tileShape->back();
    int64_t vecCols = colShape->back();
    if (!ShapedType::isDynamic(tileCols) && !ShapedType::isDynamic(vecCols) && tileCols != vecCols) {
      return op.emitOpError("column counts must match: tile has ")
             << tileCols << " columns, column vector has " << vecCols;
    }
  }
  if (failed(verifySameShape(op.getOperation(), {op.getTile(), op.getResult()}))) {
    return failure();
  }
  std::optional<Type> tileElem = getElementTypeIfKnown(op.getTile().getType());
  std::optional<Type> colElem = getElementTypeIfKnown(op.getColVec().getType());
  if (tileElem && colElem && *tileElem != *colElem) {
    return op.emitOpError("tile and column vector must share one element type");
  }
  return success();
}

LogicalResult verifyAlignedOperation(Operation *operation, bool singleValidRow) {
  if (auto op = dyn_cast<pypto::TileFullOp>(operation)) return verifyAlignedTileFull(op);
  if (auto op = dyn_cast<pypto::CreateTileOp>(operation)) return verifyAlignedCreateTile(op);
  if (auto op = dyn_cast<pypto::ReshapeOp>(operation)) return verifyAlignedReshape(op);
  if (auto op = dyn_cast<pypto::TransposeOp>(operation)) return verifyAlignedTranspose(op);
  if (auto op = dyn_cast<pypto::ReinterpretViewOp>(operation)) return verifyAlignedReinterpretView(op);
  if (auto op = dyn_cast<pypto::ReductionOp>(operation)) return verifyAlignedReduction(op);
  if (auto op = dyn_cast<pypto::LoadOp>(operation)) return verifyAlignedLoad(op);
  if (auto op = dyn_cast<pypto::SelectOp>(operation)) return verifyAlignedSelect(op);
  if (isSameShapeOp(operation) || isa<pypto::MaxOp, pypto::MinOp>(operation)) {
    SmallVector<Value> values(operation->getOperands());
    llvm::append_range(values, operation->getResults());
    return verifySameShape(operation, values);
  }
  return llvm::TypeSwitch<Operation *, LogicalResult>(operation)
    .Case<pypto::RowExpandOp, pypto::RowExpandSubOp, pypto::RowExpandMulOp, pypto::RowExpandDivOp>(
      [&](auto op) { return verifyAlignedRowExpand(op); })
    .Case([&](pypto::RowExpandAddOp op) { return verifyAlignedRowExpand(op, singleValidRow); })
    .Case<pypto::ColExpandOp, pypto::ColExpandAddOp, pypto::ColExpandSubOp, pypto::ColExpandMulOp,
          pypto::ColExpandDivOp>([&](auto op) { return verifyAlignedColExpand(op); })
    .Default([](Operation *) { return success(); });
}

struct PyptoAlignShapePass : impl::PyptoAlignShapeBase<PyptoAlignShapePass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<pypto::PyptoDialect, arith::ArithDialect>();
  }
  Shapes shapes;
  DenseMap<Value, SmallVector<unsigned>> axes;
  DenseMap<Operation *, SmallVector<Value>> loadWindows;
  DenseMap<Operation *, Shape> reshapeSources;
  llvm::SmallPtrSet<Operation *, 16> reassociatedBroadcasts;
  llvm::SmallPtrSet<Operation *, 16> scalarRowStoreViews;
  llvm::SmallPtrSet<Operation *, 16> singleRowBroadcasts;
  SmallVector<Operation *> rowBroadcastColumns;
  SmallVector<unsigned> parents;
  SmallVector<int64_t> bounds;
  SmallVector<std::pair<unsigned, int64_t>> requiredAlignments;
  SmallVector<pypto::ReductionOp> rowReductions;
  // Casts sitting on a row reduction's keepdim column (see solveShapes).
  SmallVector<pypto::CastOp> keepdimCasts;

  unsigned root(unsigned axis) {
    while (parents[axis] != axis) {
      parents[axis] = parents[parents[axis]];
      axis = parents[axis];
    }
    return axis;
  }

  LogicalResult join(unsigned a, unsigned b) {
    a = root(a);
    b = root(b);
    if (a == b) return success();
    // A dynamic axis carries its runtime extent in the operation. Keep it
    // independent of static allocation bounds while aligning the other axes.
    if ((bounds[a] < 0 || bounds[b] < 0) && bounds[a] != bounds[b]) return success();
    parents[b] = a;
    bounds[a] = std::max(bounds[a], bounds[b]);
    return success();
  }

  LogicalResult equalShapes(ValueRange values) {
    Value first;
    for (Value value : values) {
      if (!axes.count(value)) continue;
      if (!first) {
        first = value;
        continue;
      }
      if (axes[first].size() != axes[value].size()) return failure();
      for (auto [a, b] : llvm::zip(axes[first], axes[value]))
        if (failed(join(a, b))) return failure();
    }
    return success();
  }

  static bool isSingletonColumnView(pypto::ReshapeOp view) {
    auto input = dyn_cast<TileType>(view.getSource().getType());
    auto result = dyn_cast<TileType>(view.getResult().getType());
    return input && result && input.getRank() == 1 &&
           result.getRank() == 2 && result.getShape().back() == 1 &&
           (result.getShape().front() == 1 || result.getShape().front() == input.getShape().front()) &&
           view.getValidExtents().empty();
  }

  // A row read off a wider tile by dropping its unit axes keeps the source
  // window through the reshape itself, as `existingValidExtents` infers.
  // Naming the window here would lower to a re-viewing slice that clamps it
  // to `min(valid, extent)`, which the runtime cannot match against the
  // plain `valid` a sibling operand of an elementwise op carries.
  static bool dropsUnitAxesToRow(pypto::ReshapeOp view) {
    auto source = dyn_cast<TileType>(view.getSource().getType());
    auto result = dyn_cast<TileType>(view.getResult().getType());
    return source && result && result.getRank() == 1 && source.getRank() > 1 &&
           llvm::all_of(source.getShape().drop_back(), [](int64_t dim) { return dim == 1; });
  }

  // A store view spells out the live region its source chain carries: the
  // runtime infers that region through elementwise ops and window-less
  // reshapes, but `pl.store` needs it named. A rank-1 window raised onto a
  // leading unit axis (the `[N] -> [1, N]` row view) names the row count 1.
  SmallVector<Value> storeViewWindow(pypto::ReshapeOp view, ArrayRef<int64_t> original, OpBuilder &builder) {
    if (!llvm::all_of(view->getUsers(), [](Operation *user) { return isa<pypto::StoreOp>(user); })) {
      return {};
    }
    auto window = materializeValidExtents(view.getSource());
    SmallVector<Value> raised(window.begin(), window.end());
    if (raised.empty() || raised.size() > original.size()) return {};
    for (size_t axis = 0; raised.size() < original.size(); ++axis) {
      if (original[axis] != 1) return {};
      raised.insert(raised.begin(), builder.create<arith::ConstantIndexOp>(view.getLoc(), 1));
    }
    return raised;
  }

  static bool isScalarRowStoreView(pypto::ReshapeOp view, ArrayRef<int64_t> source, ArrayRef<int64_t> target) {
    if (source != ArrayRef<int64_t>({1}) || target != ArrayRef<int64_t>({1, 1}) || !view.getExtents().empty() ||
        !view.getValidExtents().empty() || view->use_empty())
      return false;
    Type elementType = cast<TileType>(view.getSource().getType()).getElementType();
    // 64-bit stores require the existing matched tile and tensor layouts.
    if (!elementType.isIntOrFloat() || elementType.getIntOrFloatBitWidth() >= 64) return false;
    return llvm::all_of(view->getUsers(), [&](Operation *op) {
      auto store = dyn_cast<pypto::StoreOp>(op);
      if (!store || store.getValue() != view.getResult()) return false;
      auto dest = dyn_cast<ShapedType>(store.getDest().getType());
      return dest && dest.hasRank() && dest.getRank() == 2 && dest.getDimSize(0) == 1 &&
             store.getOffsets().size() == 2 && matchPattern(store.getOffsets().front(), m_Zero());
    });
  }

  // Match from both ends so a retained unit axis is only projected when
  // there is exactly one ordered way to drop the source's unit axes.
  static SmallVector<unsigned> projectUnitAxes(ArrayRef<int64_t> source, ArrayRef<int64_t> target, bool reverse) {
    SmallVector<unsigned> projection;
    for (unsigned offset : llvm::seq<unsigned>(source.size())) {
      unsigned axis = reverse ? source.size() - 1 - offset : offset;
      if (projection.size() < target.size()) {
        unsigned targetAxis = reverse ? target.size() - 1 - projection.size() : projection.size();
        if (source[axis] == target[targetAxis]) {
          projection.push_back(axis);
          continue;
        }
      }
      if (source[axis] != 1) return {};
    }
    if (projection.size() != target.size()) return {};
    if (reverse) std::reverse(projection.begin(), projection.end());
    return projection;
  }

  void rememberLoadWindow(pypto::ReshapeOp view, ArrayRef<int64_t> source, ArrayRef<int64_t> target) {
    auto load = view.getSource().getDefiningOp<pypto::LoadOp>();
    if (!load || !view.getValidExtents().empty() || target.empty() || target.size() >= source.size() ||
        load.getValidExtents().size() != source.size())
      return;
    auto projection = projectUnitAxes(source, target, false);
    if (projection.empty() || projection != projectUnitAxes(source, target, true)) return;

    SmallVector<Value> window;
    for (auto [axis, valid] : llvm::enumerate(load.getValidExtents())) {
      if (llvm::is_contained(projection, axis)) {
        window.push_back(valid);
      } else if (!matchPattern(valid, m_One())) {
        return;
      }
    }
    loadWindows.try_emplace(view, std::move(window));
  }

  static bool hasSameReshapePrefix(ArrayRef<int64_t> source, ArrayRef<int64_t> target) {
    if (source.size() < 2 || target.size() < 2 || source.back() != target.back()) return false;
    auto a = getStaticNumElements(source.drop_back());
    auto b = getStaticNumElements(target.drop_back());
    return a && b && *a == *b;
  }

  bool canReassociateBroadcastPrefix(pypto::ReshapeOp view, ArrayRef<int64_t> source, ArrayRef<int64_t> target) {
    auto *producer = view.getSource().getDefiningOp();
    if (!isRowExpandFamily(producer) || source.size() == target.size() || !hasSameReshapePrefix(source, target))
      return false;
    Value carrierValue = producer->getOperand(0);
    if (carrierValue.getDefiningOp<pypto::TileFullOp>())
      return cast<TileType>(carrierValue.getType()).getShape() == source;
    auto carrier = carrierValue.getDefiningOp<pypto::ReshapeOp>();
    if (!carrier) return false;
    auto valid = carrier.getValidExtents();
    if (valid.size() != source.size()) return false;
    return llvm::all_of(llvm::zip(source, valid), [](auto entry) {
      auto [dim, extent] = entry;
      APInt n;
      return matchPattern(extent, m_ConstantInt(&n)) && n.getSExtValue() == dim;
    });
  }

  LogicalResult joinNonUnitReshapeAxes(Value src, Value dst, ArrayRef<int64_t> a, ArrayRef<int64_t> b) {
    SmallVector<unsigned> ai, bi;
    for (auto [i, dim] : llvm::enumerate(a))
      if (dim != 1) ai.push_back(i);
    for (auto [i, dim] : llvm::enumerate(b))
      if (dim != 1) bi.push_back(i);
    if (ai.size() != bi.size()) return success();
    for (auto [i, j] : llvm::zip(ai, bi))
      if (a[i] != b[j]) return success();
    for (auto [i, j] : llvm::zip(ai, bi))
      if (failed(join(axes[src][i], axes[dst][j]))) return failure();
    return success();
  }

  LogicalResult mapReshapeShape(pypto::ReshapeOp op) {
    Value src = op->getOperand(0), dst = op->getResult(0);
    if (!axes.count(src) || !axes.count(dst)) return success();
    auto a = cast<pypto::TileType>(src.getType()).getShape();
    auto b = cast<pypto::TileType>(dst.getType()).getShape();
    if (a.size() > b.size()) reshapeSources.try_emplace(op, a.begin(), a.end());
    rememberLoadWindow(op, a, b);
    if (isScalarRowStoreView(op, a, b)) {
      scalarRowStoreViews.insert(op);
      return join(axes[src][0], axes[dst][1]);
    }
    if (isSingletonColumnView(op)) {
      requiredAlignments.emplace_back(axes[src][0], allocationUnit(cast<TileType>(src.getType()).getElementType()));
      return join(axes[src][0], axes[dst][0]);
    }
    if (a == ArrayRef<int64_t>({1}) && b == ArrayRef<int64_t>({1, 1})) {
      return join(axes[src][0], axes[dst][1]);
    }
    if (a == ArrayRef<int64_t>({1, 1}) && b == ArrayRef<int64_t>({1})) {
      unsigned retained = src.getDefiningOp<pypto::LoadOp>() ? 1 : 0;
      return join(axes[src][retained], axes[dst][0]);
    }
    if (a == b) return equalShapes(ValueRange{src, dst});
    if (canReassociateBroadcastPrefix(op, a, b)) {
      reassociatedBroadcasts.insert(op);
      return join(axes[src].back(), axes[dst].back());
    }
    return joinNonUnitReshapeAxes(src, dst, a, b);
  }

  LogicalResult collectRowReductionConstraints(pypto::ReductionOp op) {
    auto kind = op.getKind();
    if (op.getAxis() != ReduceAxis::row ||
        (kind != pypto::ReduceKind::sum && kind != pypto::ReduceKind::max && kind != pypto::ReduceKind::min))
      return success();
    Value input = op.getVector(), result = op.getResult();
    auto inputType = dyn_cast<TileType>(input.getType());
    auto resultType = dyn_cast<TileType>(result.getType());
    auto scratch = op.getScratch().getDefiningOp<pypto::CreateTileOp>();
    if (!inputType || !resultType || !scratch || !axes.count(input)) return success();
    auto scratchType = scratch.getResult().getType();
    auto isStatic = [](TileType type) { return type.hasStaticShape(); };
    if (inputType.getRank() != 2 || scratchType.getRank() != 2 || resultType.getRank() < 1 ||
        !llvm::all_of(ArrayRef<TileType>{inputType, resultType, scratchType}, isStatic))
      return success();
    if (failed(join(axes[input][0], axes[result][0]))) return failure();
    // Row-major input and col-major output have different contiguous axes.
    requiredAlignments.emplace_back(axes[input][1], allocationUnit(inputType.getElementType()));
    requiredAlignments.emplace_back(axes[result][0], allocationUnit(resultType.getElementType()));
    rowReductions.push_back(op);
    return success();
  }

  LogicalResult collectSliceConstraints(pypto::SliceOp slice) {
    Value source = slice.getSource(), result = slice.getResult();
    if (slice.getDropDims() || !axes.count(source) || !axes.count(result) ||
        axes[source].empty() || axes[source].size() != axes[result].size() || slice.getWindow().empty())
      return success();
    APInt offset;
    auto type = cast<TileType>(source.getType());
    if (slice.getWindow().back() > 1 && slice.getWindow().back() == type.getShape().back() &&
        !slice.getOffsets().empty() &&
        matchPattern(slice.getOffsets().back(), m_ConstantInt(&offset)) && offset.isZero())
      return join(axes[source].back(), axes[result].back());
    return success();
  }

  LogicalResult collectTransposeConstraints(pypto::TransposeOp transpose) {
    Value src = transpose.getSource(), dst = transpose.getResult();
    if (!axes.count(src) || !axes.count(dst)) return success();
    if (axes[src].size() != axes[dst].size()) return failure();
    // Output padding belongs to the corresponding input axis, not the
    // same numbered axis. Keep the valid window on the original load.
    auto mapped = axes[src];
    std::swap(mapped[transpose.getI()], mapped[transpose.getJ()]);
    for (auto [a, b] : llvm::zip(mapped, axes[dst]))
      if (failed(join(a, b))) return failure();
    auto resultType = cast<TileType>(dst.getType());
    if (resultType.getRank() == 2 && resultType.getElementType().isBF16())
      requiredAlignments.emplace_back(axes[dst].back(), allocationUnit(resultType.getElementType()));
    return success();
  }

  // A one-element bound can still have an empty tail. Check every tile
  // input that contributes to the coefficient, including select operands.
  static bool hasStaticSingletonColumn(pypto::ReshapeOp view) {
    if (!isSingletonColumnView(view)) return false;
    SmallVector<Value> pending{view.getSource()};
    llvm::SmallPtrSet<Operation *, 16> seen;
    while (!pending.empty()) {
      Value current = pending.pop_back_val();
      auto type = dyn_cast<TileType>(current.getType());
      if (!type || !llvm::all_of(type.getShape(), [](int64_t dim) { return dim == 1; })) {
        return false;
      }
      Operation *def = current.getDefiningOp();
      if (!def) return false;
      if (!seen.insert(def).second || isa<pypto::TileFullOp>(def)) continue;
      if (auto load = dyn_cast<pypto::LoadOp>(def)) {
        if (!llvm::all_of(load.getValidExtents(), [](Value n) { return matchPattern(n, m_One()); })) {
          return false;
        }
        continue;
      }
      if (auto reshape = dyn_cast<pypto::ReshapeOp>(def)) {
        if (!reshape.getValidExtents().empty()) return false;
        pending.push_back(reshape.getSource());
        continue;
      }
      if (!isSameShapeOp(def)) return false;
      for (Value operand : def->getOperands())
        if (isa<TileType>(operand.getType())) pending.push_back(operand);
    }
    return true;
  }

  // TROWEXPANDADD matches valid rows. Only the coefficient column needs
  // extra storage rows for a broadcast from one logical element.
  bool canKeepSingleRow(pypto::RowExpandAddOp op) {
    if (!op.getTile().getDefiningOp<pypto::TileFullOp>()) return false;
    auto tile = cast<TileType>(op.getTile().getType());
    auto column = cast<TileType>(op.getRowVec().getType());
    if (!tile.hasStaticShape() || tile.getShape().front() != 1 || tile.getShape().back() <= 1 ||
        column.getShape() != ArrayRef<int64_t>({1, 1}) || op.getResult().getType() != tile)
      return false;
    if (auto view = op.getRowVec().getDefiningOp<pypto::ReshapeOp>()) return hasStaticSingletonColumn(view);
    return inheritsRowReductionValidExtents(op.getRowVec());
  }

  LogicalResult collectConstraints(Operation *op) {
    if (auto assemble = dyn_cast<pypto::AssembleOp>(op))
      return equalShapes(ValueRange{assemble.getTarget(), assemble.getResult()});
    if (auto reduction = dyn_cast<pypto::ReductionOp>(op)) return collectRowReductionConstraints(reduction);
    if (auto transpose = dyn_cast<pypto::TransposeOp>(op)) return collectTransposeConstraints(transpose);
    if (auto assign = dyn_cast<pypto::AssignOp>(op)) {
      if (isAccumulatorSlot(assign.getDest()) && assign->hasAttr("valid_size") &&
          assign.getDest().getType() == assign.getValue().getType())
        return equalShapes(assign->getOperands());
      return success();
    }
    // These families require all tile operands/results to share one shape.
    if (isSameShapeOp(op)) {
      SmallVector<Value> values(op->getOperands());
      llvm::append_range(values, op->getResults());
      return equalShapes(values);
    }
    if (auto view = dyn_cast<pypto::ReshapeOp>(op)) return mapReshapeShape(view);
    if (auto slice = dyn_cast<pypto::SliceOp>(op)) return collectSliceConstraints(slice);
    return collectBroadcastConstraints(op);
  }

  // Broadcast vectors constrain only their non-broadcast axis.
  LogicalResult collectBroadcastConstraints(Operation *op) {
    if (!isExpandFamily(op)) return success();
    Value carrier = op->getOperand(0), vector = op->getOperand(1), result = op->getResult(0);
    if (failed(equalShapes(ValueRange{carrier, result}))) return failure();
    if (!axes.count(vector) || !axes.count(result)) return success();
    if (axes[vector].size() != 2 || axes[result].size() != 2) return failure();
    if (auto add = dyn_cast<pypto::RowExpandAddOp>(op); add && canKeepSingleRow(add)) {
      singleRowBroadcasts.insert(op);
      return success();
    }
    unsigned axis = isRowExpandFamily(op) ? 0 : 1;
    if (axis == 0 && cast<TileType>(vector.getType()).getShape().back() == 1)
      rowBroadcastColumns.push_back(op);
    return join(axes[vector][axis], axes[result][axis]);
  }

  SmallVector<bool> collectRowKeepDims() {
    SmallVector<bool> rowKeepDims(parents.size(), false);
    for (auto reduction : rowReductions) {
      auto &resultAxes = axes[reduction.getResult()];
      if (resultAxes.size() == 2) rowKeepDims[root(resultAxes.back())] = true;
    }
    return rowKeepDims;
  }

  static bool isAccumulatorSlot(Value value) {
    if (!value.getDefiningOp<pypto::CreateTileOp>()) return false;
    auto tile = cast<TileType>(value.getType());
    return tile.hasStaticShape() && tile.getRank() == 1 && llvm::any_of(value.getUses(), [](OpOperand &use) {
             auto assign = dyn_cast<pypto::AssignOp>(use.getOwner());
             return assign && use.getOperandNumber() == 0 && assign->hasAttr("valid_size");
           });
  }

  static bool isXorScratch(Value value) {
    auto create = value.getDefiningOp<pypto::CreateTileOp>();
    return create && llvm::any_of(value.getUsers(), [&](Operation *user) {
             auto xorOp = dyn_cast<pypto::XorOp>(user);
             return xorOp && xorOp.getScratch() == value;
           });
  }

  // Loads, full tiles and casts seed rounding for their own dtype; a created
  // tile does so only as an accumulator slot or an xor scratch.
  static bool seedsRounding(Operation *op) {
    if (isa<pypto::LoadOp, pypto::TileFullOp, pypto::CastOp>(op)) return true;
    return isa<pypto::CreateTileOp>(op) && (isAccumulatorSlot(op->getResult(0)) || isXorScratch(op->getResult(0)));
  }

  void isolateAccumulatorInitializers() {
    SmallVector<pypto::AssignOp> assignments;
    getOperation().walk([&](pypto::AssignOp assign) {
      Value value = assign.getValue();
      if (!value.hasOneUse() && value.getDefiningOp<pypto::TileFullOp>() && assign->hasAttr("valid_size") &&
          value.getType() == assign.getDest().getType() && isAccumulatorSlot(assign.getDest()))
        assignments.push_back(assign);
    });
    for (auto assign : assignments) {
      // Rebinding an accumulator can reuse and update its initializer's
      // storage. Each slot must receive a fresh tile.
      OpBuilder builder(assign);
      auto *full = builder.clone(*assign.getValue().getDefiningOp());
      assign.getValueMutable().set(full->getResult(0));
    }
  }

  void solveShapes(ArrayRef<Operation *> ops) {
    // Supported element widths give power-of-two alignment units, so their
    // maximum satisfies every allocation sharing an axis. Loads, full tiles,
    // and casts seed rounding for their own dtype. Growth on a shared axis can then
    // activate further requirements.
    SmallVector<int64_t> alignment(parents.size(), 1);
    SmallVector<SmallVector<unsigned>> dependents(parents.size());
    SmallVector<unsigned> pending;
    auto rowKeepDims = collectRowKeepDims();
    for (auto [axis, unit] : requiredAlignments) {
      unsigned group = root(axis);
      alignment[group] = std::max(alignment[group], unit);
      pending.push_back(group);
    }
    for (Operation *op : ops) {
      if (!seedsRounding(op)) continue;
      Value value = op->getResult(0);
      if (!axes.count(value) || axes[value].empty()) continue;
      auto type = cast<pypto::TileType>(value.getType());
      Type element = type.getElementType();
      if (!TileType::isValidElementType(element)) continue;
      unsigned last = root(axes[value].back());
      // A row reduction's keepdim column is not a contiguous allocation axis;
      // such a cast gets its rows extended right before it instead.
      if (isa<pypto::CastOp>(op) && rowKeepDims[last]) {
        keepdimCasts.push_back(cast<pypto::CastOp>(op));
        continue;
      }
      int64_t unit = allocationUnit(element);
      alignment[last] = std::max(alignment[last], unit);
      bool canRound = !isa<pypto::TileFullOp>(op) || type.hasStaticShape();
      if (canRound && type.getShape().back() % unit > 0) pending.push_back(last);
      for (auto [axis, old] : llvm::zip(axes[value], type.getShape())) {
        unsigned group = root(axis);
        dependents[group].push_back(last);
        if (bounds[group] != old) pending.push_back(last);
      }
    }
    // Packing a widened coefficient column transposes it, so its rows
    // become the contiguous axis. Activate row alignment when its width grows.
    // A pure row_expand keeps the genuine [rows, 1] column, which PTOAS
    // allocates as a column tile demanding rows * sizeof(dtype) 32-byte
    // aligned, so its rows align unconditionally.
    for (Operation *broadcast : rowBroadcastColumns) {
      Value column = broadcast->getOperand(1);
      unsigned rows = root(axes[column][0]), cols = root(axes[column][1]);
      int64_t unit = allocationUnit(cast<TileType>(column.getType()).getElementType());
      alignment[rows] = std::max(alignment[rows], unit);
      dependents[cols].push_back(rows);
      if (bounds[cols] > 1 || isa<pypto::RowExpandOp>(broadcast)) pending.push_back(rows);
    }
    propagateAlignedBounds(alignment, dependents, pending);
  }

  void propagateAlignedBounds(ArrayRef<int64_t> alignment, ArrayRef<SmallVector<unsigned>> dependents,
                              SmallVectorImpl<unsigned> &pending) {
    while (!pending.empty()) {
      unsigned group = pending.pop_back_val();
      int64_t old = bounds[group], unit = alignment[group];
      if (old <= 0) continue;
      int64_t next = akg::alignUpInt64(old, unit);
      if (old == next) continue;
      bounds[group] = next;
      llvm::append_range(pending, dependents[group]);
    }
    for (auto &entry : shapes)
      for (auto [dim, axis] : llvm::zip(entry.second, axes[entry.first])) dim = bounds[root(axis)];
  }

  LogicalResult checkReshapeUsers(Value result, ArrayRef<int64_t> src) {
    for (Operation *user : result.getUsers()) {
      if (auto view = dyn_cast<pypto::ReshapeOp>(user)) {
        // A generated valid-window view can already carry the padded shape.
        if (shapes[result] == shapes[view->getResult(0)]) continue;
        auto dst = cast<pypto::TileType>(view->getResult(0).getType()).getShape();
        // Generated unflatten views can already describe the padded physical
        // shape while their source still carries its logical trailing extent.
        // Only permit regrouping an unchanged contiguous prefix here.
        auto prefixSize = [](ArrayRef<int64_t> dims) {
          int64_t size = 1;
          for (int64_t dim : dims.drop_back()) {
            if (dim <= 0 || size > std::numeric_limits<int64_t>::max() / dim) return int64_t(-1);
            size *= dim;
          }
          return size;
        };
        auto planned = ArrayRef<int64_t>(shapes[result]);
        if (!src.empty() && !dst.empty() && !view.getValidExtents().empty() &&
            (prefixSize(src) < 0 || prefixSize(src) == prefixSize(dst)) &&
            llvm::equal(src.drop_back(), planned.drop_back()) &&
            planned.back() == dst.back())
          continue;
        auto target = ArrayRef<int64_t>(shapes[view.getResult()]);
        if (reassociatedBroadcasts.contains(view) && hasSameReshapePrefix(planned, target) &&
            llvm::equal(src.drop_back(), planned.drop_back()) && llvm::equal(dst.drop_back(), target.drop_back()))
          continue;
        SmallVector<int64_t> a, b;
        auto nonUnit = [](int64_t dim) { return dim != 1; };
        llvm::copy_if(src, std::back_inserter(a), nonUnit);
        llvm::copy_if(dst, std::back_inserter(b), nonUnit);
        if (a != b) return view.emitError("cannot propagate padding through a non-unit reshape");
      }
    }
    return success();
  }

  bool inheritsRowReductionValidExtents(Value value) {
    while (value) {
      Operation *def = value.getDefiningOp();
      if (auto reduction = dyn_cast_or_null<pypto::ReductionOp>(def))
        return llvm::is_contained(rowReductions, reduction);
      value = validExtentsSource(def);
    }
    return false;
  }

  LogicalResult rewriteSliceAllocation(pypto::SliceOp slice, ArrayRef<int64_t> shape) {
    auto source = dyn_cast<TileType>(slice.getSource().getType());
    if (!source || slice.getDropDims() || slice.getOffsets().size() != shape.size() ||
        source.getRank() != static_cast<int64_t>(shape.size()))
      return slice.emitError("cannot extend the slice within its aligned source");
    auto target = TileType::get(&getContext(), source.getElementType(), shape);
    for (auto [offset, old, size, bound] : llvm::zip(slice.getOffsets(), slice.getWindow(), shape, source.getShape())) {
      if (old == size) continue;
      APInt start;
      if (bound >= size && matchPattern(offset, m_ConstantInt(&start)) && !start.isNegative() &&
          start.getSExtValue() <= bound - size) continue;
      // Keep the original slice and pad its result when extending the source view is unsafe.
      OpBuilder b(slice);
      b.setInsertionPointAfter(slice);
      auto pad = b.create<pypto::FillPadExpandOp>(slice.getLoc(), target, slice.getResult(), b.getStringAttr("zero"));
      SmallVector<Value> valid;
      llvm::transform(slice.getWindow(), std::back_inserter(valid),
                      [&](int64_t dim) -> Value { return b.create<arith::ConstantIndexOp>(slice.getLoc(), dim); });
      auto view = b.create<pypto::ReshapeOp>(slice.getLoc(), target, pad, ValueRange{}, valid);
      slice.getResult().replaceAllUsesExcept(view.getResult(), pad.getOperation());
      return success();
    }
    slice.setWindowAttr(DenseI64ArrayAttr::get(&getContext(), shape));
    slice.getResult().setType(target);
    return success();
  }

  static bool hasColExpandWindow(OpOperand &use, ArrayRef<int64_t> shape) {
    Operation *expand = use.getOwner();
    if (use.getOperandNumber() != 0 || !isColExpandFamily(expand)) return false;
    Value result = expand->getResult(0);
    return llvm::all_of(result.getUsers(), [&](Operation *op) {
      auto view = dyn_cast<pypto::ReshapeOp>(op);
      if (!view || view.getResult().getType() != result.getType() || view.getValidExtents().size() != shape.size())
        return false;
      return llvm::all_of(llvm::zip(shape, view.getValidExtents()), [](auto pair) {
        auto [bound, extent] = pair;
        APInt size;
        return matchPattern(extent, m_ConstantInt(&size)) && size.getSExtValue() == bound;
      });
    });
  }

  void rewriteFullAllocation(pypto::TileFullOp full, TileType type, ArrayRef<int64_t> shape,
                             OpBuilder &builder, llvm::function_ref<SmallVector<Value>(ArrayRef<int64_t>)> constants) {
    Value result = full->getResult(0);
    // Preserve the full tile's old window unless a reshape already applies
    // it, either directly or to a column broadcast's result.
    full->setOperands(constants(shape));
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : result.getUses()) {
      if (isa<pypto::ReshapeOp>(use.getOwner()) || hasColExpandWindow(use, type.getShape())) continue;
      uses.push_back(&use);
    }
    if (!uses.empty()) {
      builder.setInsertionPointAfter(full);
      auto physical = constants(shape);
      auto valid = constants(type.getShape());
      auto viewType = pypto::TileType::get(&getContext(), type.getElementType(), shape);
      Value view =
        builder.create<pypto::ReshapeOp>(full.getLoc(), viewType, result, ValueRange(physical), ValueRange(valid));
      for (OpOperand *use : uses) use->set(view);
    }
  }

  static bool inheritsLoadMatrixWindow(pypto::ReshapeOp view, ArrayRef<int64_t> shape) {
    auto load = view.getSource().getDefiningOp<pypto::LoadOp>();
    if (!load || shape.size() != 2) return false;
    auto source = cast<TileType>(view.getSource().getType()).getShape();
    auto valid = load.getValidExtents();
    // Dropping leading unit dimensions preserves the loaded matrix and its valid rows and columns.
    return source.size() > 2 && source.take_back(2) == shape && valid.size() == source.size() &&
           llvm::all_of(source.drop_back(2), [](int64_t size) { return size == 1; }) &&
           llvm::all_of(valid.drop_back(2), [](Value size) { return matchPattern(size, m_One()); });
  }

  static bool needsRowExpansion(pypto::ReshapeOp view, ArrayRef<int64_t> original, ArrayRef<int64_t> shape) {
    auto source = dyn_cast<TileType>(view.getSource().getType());
    return !isSingletonColumnView(view) && original.size() == 2 && original.front() == 1 && shape.front() > 1 &&
           view.getSource().getDefiningOp() && source && source.getRank() > 0 &&
           source.getShape().back() == shape.back() &&
           llvm::all_of(source.getShape().drop_back(), [](int64_t dim) { return dim == 1; });
  }

  LogicalResult rewriteReshapeAllocation(pypto::ReshapeOp view, Value result, pypto::TileType type,
                                          ArrayRef<int64_t> shape, OpBuilder &builder,
                                          llvm::function_ref<SmallVector<Value>(ArrayRef<int64_t>)> constants) {
    auto original = type.getShape();
    if (needsRowExpansion(view, original, shape)) {
      SmallVector<int64_t> rowShape{1, shape.back()};
      view.getExtentsMutable().assign(constants(rowShape));
      result.setType(TileType::get(&getContext(), type.getElementType(), rowShape));
      SmallVector<OpOperand *> uses;
      llvm::transform(result.getUses(), std::back_inserter(uses), [](OpOperand &use) { return &use; });
      builder.setInsertionPointAfter(view);
      auto expandedType = TileType::get(&getContext(), type.getElementType(), shape);
      Value expanded = builder.create<pypto::FillPadExpandOp>(view.getLoc(), expandedType, result,
                                                              builder.getStringAttr("zero"));
      auto extents = constants(shape);
      SmallVector<Value> valid;
      valid.assign(view.getValidExtents().begin(), view.getValidExtents().end());
      if (valid.empty()) {
        ArrayRef<int64_t> physical;
        auto window = materializeValidExtents(view.getSource(), &physical);
        valid = constants(original);
        if (!window.empty()) {
          if (physical.size() != window.size()) return view.emitError("invalid source window rank");
          Value length = window.front();
          for (size_t i = 1; i < window.size(); ++i) {
            APInt n;
            if (matchPattern(length, m_One())) {
              length = window[i];
            } else if (matchPattern(window[i], m_ConstantInt(&n)) && n.getSExtValue() == physical[i]) {
              length = builder.createOrFold<arith::MulIOp>(view.getLoc(), length, window[i]);
            } else {
              return view.emitError("cannot flatten a non-contiguous valid window into one row");
            }
          }
          valid.back() = length;
        }
      }
      Value window = builder.create<pypto::ReshapeOp>(view.getLoc(), expandedType, expanded, extents, valid);
      for (OpOperand *use : uses) use->set(window);
      shapes[result] = rowShape;
      return success();
    }
    // PL reshape preserves the row sum's valid region through unit axes.
    // The old physical result shape can be larger than that region.
    if (scalarRowStoreViews.contains(view)) {
      view.getValidExtentsMutable().assign(constants(original));
    } else if (view.getValidExtents().empty() && !inheritsRowReductionValidExtents(view.getSource()) &&
               !isSingletonColumnView(view) && !dropsUnitAxesToRow(view) &&
               !reassociatedBroadcasts.contains(view) && !inheritsLoadMatrixWindow(view, shape)) {
      auto window = loadWindows.find(view);
      if (window != loadWindows.end()) {
        view.getValidExtentsMutable().assign(window->second);
      } else {
        // A view feeding a store inherits the live region of its source
        // chain; the other views stay window-less, since naming a window
        // lowers to a re-viewing slice the runtime cannot match against a
        // sibling's plain window.
        auto valid = storeViewWindow(view, original, builder);
        if (valid.empty()) valid = constants(original);
        view.getValidExtentsMutable().assign(valid);
      }
    }
    view.getExtentsMutable().assign(constants(shape));
    return success();
  }

  LogicalResult rewriteAllocation(Value result, pypto::TileType type, ArrayRef<int64_t> shape) {
    Operation *op = result.getDefiningOp();
    OpBuilder builder(op);
    auto constants = [&](ArrayRef<int64_t> dims) {
      SmallVector<Value> values;
      llvm::transform(dims, std::back_inserter(values),
                      [&](int64_t dim) -> Value { return builder.create<arith::ConstantIndexOp>(op->getLoc(), dim); });
      return values;
    };
    if (auto load = dyn_cast<pypto::LoadOp>(op)) {
      auto valid = load.getValidExtents();
      auto source = cast<ShapedType>(load.getSource().getType());
      if (source.getRank() != static_cast<int64_t>(shape.size()))
        return load.emitError("rank-reduced padding requires an explicit dimension mapping");
      SmallVector<Value> kept(valid.begin(), valid.end());
      if (kept.empty()) kept = constants(type.getShape());
      load.getPaddedShapesMutable().assign(constants(shape));
      load.getValidExtentsMutable().assign(kept);
    } else if (isXorScratch(result) && type.getRank() == 2) {
      auto scratch = cast<pypto::CreateTileOp>(op);
      if (scratch.getValidExtents().empty()) scratch.getValidExtentsMutable().assign(constants(type.getShape()));
    } else if (auto full = dyn_cast<pypto::TileFullOp>(op)) {
      rewriteFullAllocation(full, type, shape, builder, constants);
    } else if (auto slice = dyn_cast<pypto::SliceOp>(op)) {
      return rewriteSliceAllocation(slice, shape);
    } else if (auto view = dyn_cast<pypto::ReshapeOp>(op)) {
      return rewriteReshapeAllocation(view, result, type, shape, builder, constants);
    }
    return success();
  }

  void rewriteRowReductionScratch(pypto::ReductionOp op) {
    Value input = op.getVector();
    auto inputType = dyn_cast<TileType>(input.getType());
    auto scratch = op.getScratch().getDefiningOp<pypto::CreateTileOp>();
    if (!inputType || !inputType.hasStaticShape() || !scratch) return;
    auto type = scratch.getResult().getType();
    if (!type.hasStaticShape() || inputType.getRank() != type.getRank() || type.getRank() < 2) return;
    auto oldShape = type.getShape();
    auto inputShape = inputType.getShape();
    if (type.getRank() > 2 && oldShape.drop_back() != inputShape.drop_back()) return;
    Shape shape;
    for (auto [old, bound] : llvm::zip(oldShape, inputShape)) shape.push_back(std::max(old, bound));
    int64_t unit = allocationUnit(type.getElementType());
    shape.back() = llvm::alignTo(shape.back(), unit);
    ValueRange valid = scratch.getValidExtents();
    if (type.getRank() == 2) {
      ValueRange inputValid = materializeValidExtents(input);
      if (inputValid.size() == 2) valid = inputValid;
    }
    if (oldShape == ArrayRef<int64_t>(shape) && llvm::equal(valid, scratch.getValidExtents())) return;

    OpBuilder builder(op);
    auto allocation = TileType::get(&getContext(), type.getElementType(), shape);
    auto replacement = builder.create<pypto::CreateTileOp>(scratch.getLoc(), allocation, valid);
    op.getScratchMutable().set(replacement.getResult());
    if (scratch->use_empty()) scratch.erase();
  }

  LogicalResult applyShapePlan(Operation *op) {
    for (Value result : op->getResults()) {
      auto it = shapes.find(result);
      if (it == shapes.end()) continue;
      auto type = cast<pypto::TileType>(result.getType());
      if (type.getShape() == ArrayRef<int64_t>(it->second)) continue;
      if (!isSameShapeOp(op) && !isa<pypto::TransposeOp>(op) && !isExpandFamily(op) &&
          llvm::any_of(it->second, [](int64_t dim) { return dim < 0; }))
        return op->emitError("shape alignment requires static allocation bounds");
      if (!isSameShapeOp(op) &&
          !isa<pypto::LoadOp, pypto::TileFullOp, pypto::ReshapeOp, pypto::TransposeOp, pypto::SliceOp,
               pypto::AssembleOp>(op) &&
          !isAccumulatorSlot(result) && !isXorScratch(result) && !isExpandFamily(op) &&
          !llvm::is_contained(rowReductions, dyn_cast<pypto::ReductionOp>(op)))
        return op->emitError("shape alignment reached an unsupported producer");
      if (failed(checkReshapeUsers(result, type.getShape()))) return failure();
      if (failed(rewriteAllocation(result, type, it->second))) return failure();
      if (!isa<pypto::SliceOp>(op) && result.getType() == type)
        result.setType(pypto::TileType::get(&getContext(), type.getElementType(), it->second));
    }
    return success();
  }

  static Shape getCropWindow(ArrayRef<int64_t> source, ValueRange valid, ArrayRef<int64_t> target,
                             ArrayRef<unsigned> projection) {
    if (projection.empty()) return {};
    Shape window(source.size(), 1);
    for (auto [axis, size] : llvm::enumerate(source)) {
      auto retained = llvm::find(projection, axis);
      if (retained == projection.end()) {
        if (valid.size() == source.size() && !matchPattern(valid[axis], m_One())) return {};
        continue;
      }
      auto resultAxis = std::distance(projection.begin(), retained);
      window[axis] = target[resultAxis];
      if (window[axis] > size) return {};
    }
    return window;
  }

  static void alignSingletonSlice(pypto::ReshapeOp view, TileType target, const Shape &logical) {
    auto slice = view.getSource().getDefiningOp<pypto::SliceOp>();
    if (logical != Shape({1, 1}) || !slice || !slice->hasOneUse() || slice.getDropDims()) return;
    auto src = dyn_cast<TileType>(slice.getSource().getType());
    int64_t n = slice.getWindow().front();
    if (!src || !src.hasStaticShape() || n <= 1 || slice.getWindow().back() != 1 || src.getShape().back() < n ||
        target.getShape() != ArrayRef<int64_t>({n}) || n % allocationUnit(target.getElementType()) != 0 ||
        view.getValidExtents().size() != 1 || !matchPattern(view.getValidExtents().front(), m_One()) ||
        !llvm::all_of(slice.getOffsets(), [](Value v) { return matchPattern(v, m_Zero()); }))
      return;
    slice.setWindowAttr(DenseI64ArrayAttr::get(view.getContext(), {1, n}));
    slice.getResult().setType(TileType::get(target.getElementType(), {1, n}));
  }

  void cropPaddedReshape(pypto::ReshapeOp view) {
    auto it = reshapeSources.find(view);
    if (it == reshapeSources.end()) return;
    auto source = cast<TileType>(view.getSource().getType());
    auto target = cast<TileType>(view.getResult().getType());
    alignSingletonSlice(view, target, it->second);
    if (!source.hasStaticShape() || !target.hasStaticShape() ||
        getStaticNumElements(source.getShape()) == getStaticNumElements(target.getShape()))
      return;
    ValueRange valid = materializeValidExtents(view.getSource());
    Shape logical = it->second;
    if (valid.size() == logical.size()) {
      for (auto [axis, extent] : llvm::enumerate(valid))
        if (matchPattern(extent, m_One())) logical[axis] = 1;
    }
    // A unit axis that acquired padding still contributes a single logical
    // plane. Prefer keeping the minor axis when several unit axes are equal.
    Shape resultShape(target.getShape());
    for (auto [axis, extent] : llvm::enumerate(view.getValidExtents()))
      if (matchPattern(extent, m_One())) resultShape[axis] = 1;
    auto projection = projectUnitAxes(logical, resultShape, true);
    auto window = getCropWindow(source.getShape(), valid, target.getShape(), projection);
    if (window.empty()) {
      projection = projectUnitAxes(logical, resultShape, false);
      window = getCropWindow(source.getShape(), valid, target.getShape(), projection);
    }
    if (window.empty()) return;
    Shape dropped;
    for (unsigned axis : llvm::seq<unsigned>(source.getRank()))
      if (!llvm::is_contained(projection, axis)) dropped.push_back(axis);
    OpBuilder builder(view);
    Value zero = builder.create<arith::ConstantIndexOp>(view.getLoc(), 0);
    Value input = view.getSource();
    auto physical = source.getShape();
    // PyPTO's slice operates on 2D tiles. Drop already-unit leading axes
    // before cropping the inner plane.
    if (physical.size() == 3 && physical.front() == 1 && !dropped.empty() && dropped.front() == 0) {
      auto inner = TileType::get(&getContext(), source.getElementType(), physical.drop_front());
      input = builder.create<pypto::ReshapeOp>(view.getLoc(), inner, input, ValueRange{}, ValueRange{});
      window.erase(window.begin());
      dropped.erase(dropped.begin());
      for (int64_t &axis : dropped) --axis;
    }
    SmallVector<Value> offsets(window.size(), zero);
    Value cropped = builder.create<pypto::SliceOp>(view.getLoc(), target, input, builder.getDenseI64ArrayAttr(window),
                                                   offsets, builder.getDenseI64ArrayAttr(dropped));
    view.getSourceMutable().set(cropped);
  }

  // The live row window of a value produced from a row reduction: the
  // reduction keeps the input's row window, and same-shape ops and reshapes
  // pass it through.
  ValueRange rowReductionWindow(Value value) {
    while (value) {
      Operation *def = value.getDefiningOp();
      if (auto reduction = dyn_cast_or_null<pypto::ReductionOp>(def))
        return materializeValidExtents(reduction.getVector());
      if (auto reshape = dyn_cast_or_null<pypto::ReshapeOp>(def)) {
        value = reshape.getSource();
        continue;
      }
      value = validExtentsSource(def);
    }
    return {};
  }

  // The cast backend converts a row reduction's keepdim column through a
  // row-major [1, R] temp whose single row is the R result rows, so R must
  // fill 32 bytes in the target dtype (16 rows for bf16). The column itself
  // cannot grow (keepdim), so the rows are extended right before the cast and
  // the result is re-viewed with the live window, which fillpad_expand drops.
  void expandKeepdimCastOperand(pypto::CastOp castOp) {
    auto source = cast<pypto::TileType>(castOp.getSource().getType());
    auto target = cast<pypto::TileType>(castOp.getResult().getType());
    int64_t rows = allocationUnit(target.getElementType());
    ValueRange window = rowReductionWindow(castOp.getSource());
    if (source.getShape().front() >= rows || window.size() != 2) return;
    OpBuilder builder(castOp);
    auto loc = castOp.getLoc();
    auto expanded = TileType::get(&getContext(), source.getElementType(), {rows, 1});
    castOp.getSourceMutable().set(
      builder.create<pypto::FillPadExpandOp>(loc, expanded, castOp.getSource(), builder.getStringAttr("zero")));
    castOp.getResult().setType(TileType::get(&getContext(), target.getElementType(), {rows, 1}));
    builder.setInsertionPointAfter(castOp);
    auto live =
      builder.create<pypto::ReshapeOp>(loc, castOp.getResult().getType(), castOp.getResult(), ValueRange{},
                                       ValueRange{window.front(), builder.create<arith::ConstantIndexOp>(loc, 1)});
    castOp.getResult().replaceAllUsesExcept(live, live.getOperation());
  }

  // Strip-mine a unit-stride loop that stores individual lanes of a row tile.
  // Reuse the loop body so all destination index expressions keep their meaning.
  static bool isLaneStoreCandidate(pypto::RangeOp loop, pypto::SliceOp slice) {
    Block &body = loop.getBody().front();
    return !slice.getDropDims() && slice.getWindow() == ArrayRef<int64_t>({1, 1}) && slice->hasOneUse() &&
           isa<pypto::StoreOp>(*slice->user_begin()) && matchPattern(loop.getLowerBound(), m_Zero()) &&
           matchPattern(loop.getStep(), m_One()) && matchPattern(slice.getOffsets()[0], m_Zero()) &&
           slice.getOffsets()[1] == body.getArgument(0);
  }

  static bool tryRewritePackedLaneStore(pypto::RangeOp loop, Block &body, pypto::StoreOp store, OpBuilder &builder,
                                        Location loc, Value base, Value rows, Value count, TileType square) {
    auto dest = dyn_cast<MemRefType>(store.getDest().getType());
    if (!dest || dest.getRank() != 2 || !dest.getLayout().isIdentity() || store.getOffsets().size() != 2 ||
        store->getBlock() != &body || std::distance(body.begin(), body.end()) != 3)
      return false;
    auto row = store.getOffsets()[0].getDefiningOp<arith::AddIOp>();
    if (!row || row->getBlock() != &body || row.getRhs() != body.getArgument(0) ||
        row.getLhs() == body.getArgument(0) ||
        store.getOffsets()[1] == body.getArgument(0) || store.getOffsets()[1] == row.getResult())
      return false;
    Value start = builder.create<arith::AddIOp>(loc, row.getLhs(), base);
    Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
    Value column = builder.create<pypto::ReshapeOp>(loc, square, rows, ValueRange{}, ValueRange{count, one});
    builder.create<pypto::StoreOp>(loc, column, store.getDest(), ValueRange{start, store.getOffsets()[1]});
    loop.erase();
    return true;
  }

  static void alignLaneStore(pypto::RangeOp loop) {
    Block &body = loop.getBody().front();
    auto slice = dyn_cast_or_null<pypto::SliceOp>(body.empty() ? nullptr : &body.front());
    if (!slice || !isLaneStoreCandidate(loop, slice))
      return;
    Value iv = body.getArgument(0);
    Value zero = loop.getLowerBound(), one = loop.getStep(), elements = loop.getUpperBound();
    Value rowInput = slice.getSource();
    auto tile = dyn_cast<TileType>(rowInput.getType());
    if (!tile || !tile.hasStaticShape() || tile.getRank() != 2 || tile.getShape()[0] != 1)
      return;
    Type elem = tile.getElementType();
    int64_t rowWidth = allocationUnit(elem);
    int64_t alignedWidth = llvm::alignTo(tile.getShape()[1], rowWidth);
    OpBuilder builder(loop);
    Location loc = loop.getLoc();
    // Each square starts with one output block. Pad the final window so all
    // physical reads are in bounds, including when the logical tail is partial.
    int64_t windowWidth = rowWidth * rowWidth;
    rowInput = builder.create<pypto::FillPadExpandOp>(
        loc, pypto::TileType::get(elem, {1, alignedWidth + windowWidth - rowWidth}), rowInput,
        builder.getStringAttr("zero"));
    Value step = builder.create<arith::ConstantIndexOp>(loc, rowWidth);
    auto chunks = builder.create<pypto::RangeOp>(loc, zero, elements, step);
    Block *chunkBody = builder.createBlock(&chunks.getBody(), {}, {builder.getIndexType()}, {loc});
    Value base = chunkBody->getArgument(0);
    Value chunk = builder.create<pypto::SliceOp>(
        loc, pypto::TileType::get(elem, {1, windowWidth}), rowInput,
        builder.getDenseI64ArrayAttr({1, windowWidth}), ValueRange{zero, base}, DenseI64ArrayAttr{});
    // Transposing the first row into the first column aligns every output lane.
    auto square = pypto::TileType::get(elem, {rowWidth, rowWidth});
    Value transposeInput = builder.create<pypto::ReshapeOp>(loc, square, chunk, ValueRange{}, ValueRange{});
    Value rows = builder.create<pypto::TransposeOp>(loc, square, transposeInput, 0, 1);
    llvm::APInt bound;
    Value count = step;
    if (!matchPattern(elements, m_ConstantInt(&bound)) || bound.getSExtValue() % rowWidth != 0) {
      Value remaining = builder.create<arith::SubIOp>(loc, elements, base);
      count = builder.create<arith::MinSIOp>(loc, remaining, step);
    }
    // A packed matrix supplies the GM row stride. The first column of
    // the transposed square holds all lanes, including a possible tail.
    auto store = cast<pypto::StoreOp>(*slice->user_begin());
    if (tryRewritePackedLaneStore(loop, body, store, builder, loc, base, rows, count, square)) return;
    loop->moveBefore(chunkBody, chunkBody->end());
    loop.getUpperBoundMutable().assign(count);
    builder.setInsertionPoint(slice);
    Value index = builder.create<arith::AddIOp>(loc, base, iv);
    iv.replaceAllUsesExcept(index, index.getDefiningOp());
    Value lane = builder.create<pypto::SliceOp>(
        loc, TileType::get(elem, {1, rowWidth}), rows, builder.getDenseI64ArrayAttr({1, rowWidth}),
        ValueRange{iv, zero}, DenseI64ArrayAttr{});
    Value narrowed = builder.create<pypto::ReshapeOp>(loc, lane.getType(), lane, ValueRange{}, ValueRange{one, one});
    slice.getResult().replaceAllUsesWith(narrowed);
    slice.erase();
  }

  // A pure row_expand reads its [rows, 1] column as a DN tile, which PTOAS
  // allocates only for 32-byte aligned rows. A scalar whose source the
  // alignment does not pad (a splat or a reduction result) leaves one row:
  // fall back to the zero-carrier addition, whose codegen takes the packed
  // column.
  void lowerUnalignedPureRowExpands() {
    getOperation().walk([&](pypto::RowExpandOp expand) {
      auto column = cast<TileType>(expand.getRowVec().getType());
      if (!column.hasStaticShape()) return;
      int64_t rows = column.getShape().front();
      if (rows >= 2 && (rows * column.getElementType().getIntOrFloatBitWidth()) % 256 == 0) return;
      OpBuilder builder(expand);
      auto lowered = builder.create<pypto::RowExpandAddOp>(expand.getLoc(), expand.getResult().getType(),
                                                           expand.getTile(), expand.getRowVec());
      expand.getResult().replaceAllUsesWith(lowered.getResult());
      expand.erase();
    });
  }

  // Expose contiguous columns as rows locally. A private compare mask stays
  // in row form until its select consumes it, since PyPTO packs it by row.
  static void runColumnAsRow(Operation *op) {
    OpBuilder builder(op);
    auto loc = op->getLoc();
    auto row = [](TileType type) { return TileType::get(type.getElementType(), {1, type.getShape().front()}); };
    for (OpOperand &operand : op->getOpOperands()) {
      auto type = dyn_cast<TileType>(operand.get().getType());
      if (!type || type.getShape().back() != 1) continue;
      operand.set(builder.create<pypto::ReshapeOp>(loc, row(type), operand.get(), ValueRange{}, ValueRange{}));
    }
    Value result = op->getResult(0);
    auto column = cast<TileType>(result.getType());
    result.setType(row(column));
    if (isa<pypto::CmpOp>(op)) return;
    builder.setInsertionPointAfter(op);
    auto restored = builder.create<pypto::ReshapeOp>(loc, column, result, ValueRange{}, ValueRange{});
    result.replaceAllUsesExcept(restored.getResult(), restored.getOperation());
  }

  // A2/A3 TFILLPAD computes right padding from the column count.
  static void padColumnAsRow(pypto::FillPadExpandOp pad) {
    auto src = dyn_cast<TileType>(pad.getSource().getType());
    auto dst = dyn_cast<TileType>(pad.getResult().getType());
    if (!src || !dst || src.getRank() != 2 || dst.getRank() != 2) return;
    auto from = src.getShape();
    auto to = dst.getShape();
    if (from[1] != 1 || to[1] != 1 || from[0] <= 1 || to[0] <= from[0]) return;
    runColumnAsRow(pad);
  }

  // The compare needs an aligned row on both A2/A3 and A5. A2/A3 also
  // size TSELS scratch from the source width before backend layout repair.
  static void selectColumnAsRow(pypto::SelectOp select) {
    auto cmp = select.getCondition().getDefiningOp<pypto::CmpOp>();
    auto mask = dyn_cast<TileType>(select.getCondition().getType());
    if (!cmp || !cmp->hasOneUse() || !mask || mask.getRank() != 2) return;
    auto shape = mask.getShape();
    if (shape[1] != 1 || shape[0] <= 1 || !isa<TileType>(select.getResult().getType())) return;
    for (Value v : {cmp.getLhs(), cmp.getRhs(), select.getTrueValue(), select.getFalseValue(), select.getResult()}) {
      auto type = dyn_cast<TileType>(v.getType());
      if (type && (type.getShape() != shape || shape[0] % allocationUnit(type.getElementType()) != 0)) return;
    }
    runColumnAsRow(cmp);
    runColumnAsRow(select);
  }

  void legalizeColumnOps() {
    auto arch = getOperation()->getAttrOfType<StringAttr>("arch");
    const auto *config = arch ? akg::findHardwareConfig(arch.str()) : nullptr;
    if (!config) return;
    if (!config->isRegBasedArch) {
      getOperation().walk(padColumnAsRow);
    }
    getOperation().walk(selectColumnAsRow);
  }

  void runOnOperation() override {
    shapes.clear();
    axes.clear();
    loadWindows.clear();
    reshapeSources.clear();
    reassociatedBroadcasts.clear();
    scalarRowStoreViews.clear();
    singleRowBroadcasts.clear();
    parents.clear();
    bounds.clear();
    requiredAlignments.clear();
    rowReductions.clear();
    keepdimCasts.clear();
    getOperation().walk([](pypto::RangeOp loop) { alignLaneStore(loop); });
    rowBroadcastColumns.clear();
    isolateAccumulatorInitializers();
    // Full tiles allocate private storage and have no observable unused results.
    getOperation().walk([](pypto::TileFullOp full) {
      if (full->use_empty()) full.erase();
    });
    SmallVector<Operation *> ops;
    getOperation().walk([&](Operation *op) {
      ops.push_back(op);
      for (Value value : op->getResults()) {
        auto type = dyn_cast<pypto::TileType>(value.getType());
        if (!type) continue;
        shapes.try_emplace(value, type.getShape().begin(), type.getShape().end());
        for (int64_t dim : type.getShape()) {
          unsigned id = parents.size();
          axes[value].push_back(id);
          parents.push_back(id);
          bounds.push_back(dim);
        }
      }
    });
    auto incompatible = llvm::find_if(ops, [&](Operation *op) { return failed(collectConstraints(op)); });
    if (incompatible != ops.end()) {
      (*incompatible)->emitError("incompatible tile shape constraints");
      signalPassFailure();
      return;
    }
    solveShapes(ops);
    if (llvm::any_of(ops, [&](Operation *op) { return failed(applyShapePlan(op)); })) {
      signalPassFailure();
      return;
    }
    lowerUnalignedPureRowExpands();
    for (Operation *broadcast : rowBroadcastColumns) {
      // Only the arithmetic members read the packed single-row carrier; a
      // pure row_expand keeps its [rows, 1] column as is.
      if (isa<pypto::RowExpandOp>(broadcast)) continue;
      Value coeff = broadcast->getOperand(1);
      auto type = cast<TileType>(coeff.getType());
      auto shape = type.getShape();
      if (shape[1] <= 1) continue;
      OpBuilder builder(broadcast);
      Location loc = broadcast->getLoc();
      auto tile = [&](int64_t r, int64_t c) { return TileType::get(type.getElementType(), {r, c}); };
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      auto valid = materializeValidExtents(coeff);
      Value transposed = builder.create<pypto::TransposeOp>(loc, tile(shape[1], shape[0]), coeff, 0, 1);
      Value row = builder.create<pypto::SliceOp>(loc, tile(1, shape[0]), transposed,
          builder.getDenseI64ArrayAttr({1, shape[0]}), ValueRange{zero, zero}, DenseI64ArrayAttr{});
      Value packed = builder.create<pypto::ReshapeOp>(loc, tile(shape[0], 1), row, ValueRange{}, valid);
      broadcast->setOperand(1, packed);
    }
    for (auto cast : keepdimCasts) expandKeepdimCastOperand(cast);
    for (auto reduction : rowReductions) rewriteRowReductionScratch(reduction);
    getOperation().walk([&](pypto::ReductionOp reduction) {
      auto input = dyn_cast<TileType>(reduction.getVector().getType());
      if (input && input.getRank() > 2 && reduction.getAxis() == ReduceAxis::row) rewriteRowReductionScratch(reduction);
    });
    getOperation().walk([&](pypto::ReshapeOp view) { cropPaddedReshape(view); });
    getOperation().walk([](pypto::StoreOp store) { materializeValidExtents(store.getValue()); });
    legalizeColumnOps();
    if (getOperation()
          .walk([&](Operation *op) {
            if (failed(verifyAlignedOperation(op, singleRowBroadcasts.contains(op)))) return WalkResult::interrupt();
            return WalkResult::advance();
          })
          .wasInterrupted())
      signalPassFailure();
  }
};
}  // namespace
std::unique_ptr<Pass> createPyptoAlignShapePass() { return std::make_unique<PyptoAlignShapePass>(); }

// Follow a promoted row through unit reshapes and at most one reduction.
// A null value denotes full width. Unsupported mappings keep the scalar select.
FailureOr<Value> pypto::getTileValidWidth(Value value, int64_t width) {
  std::optional<unsigned> retained;
  while (Operation *op = value.getDefiningOp()) {
    if (isa<TileFullOp>(op)) return Value{};
    if (auto reduce = dyn_cast<ReductionOp>(op)) {
      if (retained) return failure();
      retained = reduce.getAxis() == ReduceAxis::row ? 0 : 1;
      value = reduce.getVector();
      continue;
    }
    if (auto load = dyn_cast<LoadOp>(op)) return projectValidWidth(value, load.getValidExtents(), width, retained);
    auto view = dyn_cast<ReshapeOp>(op);
    if (view && !view.getValidExtents().empty())
      return projectValidWidth(value, view.getValidExtents(), width, retained);
    if (!view && (!isSameShapeOp(op) || (!isa<SelectOp>(op) && !isa<TileType>(op->getOperand(0).getType()))))
      return failure();
    value = validExtentsSource(op);
    if (!value) return failure();
  }
  return Value{};
}

}  // namespace mlir
