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

#include "akg/Conversion/PyptoToEmitPy/PyptoToEmitPy.h"

#include <algorithm>
#include <iomanip>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>

#include "akg/Dialect/EmitPy/IR/EmitPyOps.h"
#include "akg/Dialect/EmitPy/IR/EmitPyTypes.h"
#include "akg/Dialect/NPUVector/IR/NPUVector.h"
#include "akg/Dialect/Pypto/IR/PyptoOps.h"
#include "akg/Dialect/Pypto/IR/PyptoTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"

using namespace mlir;  // NOLINT(build/namespaces)

namespace emitpy = mlir::emitpy;
namespace npuvector = mlir::npuvector;
namespace pypto = mlir::pypto;

namespace mlir {

#define GEN_PASS_DEF_CONVERTPYPTOTOEMITPY
#include "akg/Conversion/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// PyPTO type mapping
//===----------------------------------------------------------------------===//

/// Maps an MLIR scalar element type onto the PyPTO dtype name, e.g.
/// f32 -> "pl.FP32", i32 -> "pl.INT32". Mirrors the mapping in
/// VectorToPypto.cpp; kept local so the pypto lowering does not depend on
/// the vector-to-emitpy conversion library.
static std::optional<std::string> pyptoDtypeName(Type type) {
  if (isa<FloatType>(type)) {
    if (isa<Float8E4M3FNType>(type)) {
      return std::string("pl.FP8E4M3FN");
    }
    if (isa<Float8E5M2Type>(type)) {
      return std::string("pl.FP8E5M2");
    }
    if (type.isF16()) {
      return std::string("pl.FP16");
    }
    if (type.isBF16()) {
      return std::string("pl.BF16");
    }
    if (type.isF32()) {
      return std::string("pl.FP32");
    }
    return std::nullopt;  // f64 and friends have no PyPTO dtype
  }
  if (auto intType = dyn_cast<IntegerType>(type)) {
    bool unsignedInt = intType.isUnsigned();
    switch (intType.getWidth()) {
      case 1:
        return std::string("pl.BOOL");
      case 8:
        return std::string(unsignedInt ? "pl.UINT8" : "pl.INT8");
      case 16:
        return std::string(unsignedInt ? "pl.UINT16" : "pl.INT16");
      case 32:
        return std::string(unsignedInt ? "pl.UINT32" : "pl.INT32");
      case 64:
        return std::string(unsignedInt ? "pl.UINT64" : "pl.INT64");
      default:
        return std::nullopt;
    }
  }
  if (isa<IndexType>(type)) {
    return std::string("pl.INT64");
  }
  return std::nullopt;
}

/// The dtype name carried by an op result: a tile's element type, a
/// container's element type (the pipeline form keeps vector/npuvector
/// result types), or the scalar type itself.
static std::optional<std::string> resultDtypeName(Type type) {
  if (auto tile = dyn_cast<pypto::TileType>(type)) {
    return pyptoDtypeName(tile.getElementType());
  }
  return pyptoDtypeName(getElementTypeOrSelf(type));
}

/// Renders a shape as a Python list literal, e.g. {4, 8} -> "[4, 8]".
static std::string shapeToPythonListText(ArrayRef<int64_t> shape) {
  std::string text;
  llvm::raw_string_ostream rso(text);
  rso << "[";
  llvm::interleaveComma(shape, rso);
  rso << "]";
  rso.flush();
  return text;
}

/// Renders an integer value as Python source text.
static std::optional<std::string> intToPythonText(const APInt &value) {
  if (value.getSignificantBits() > 64) {
    return std::nullopt;
  }
  return std::to_string(value.getSExtValue());
}

/// Renders a float value as Python source text. Mirrors the helper in
/// VectorToPypto.cpp; kept local so the pass stays self-contained.
static std::string floatToPythonText(APFloat value) {
  if (value.isInfinity() || value.isNaN()) {
    // Non-finite values have no Python numeric literal, and the PIL parser
    // rejects a float('inf') call ("Unsupported function call") wherever it
    // appears (pl.const argument, tile.full fill value). Spell the exact
    // IEEE 754 binary64 bit pattern with the lossless dump form instead.
    bool losesInfo = false;
    value.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven, &losesInfo);
    // Inf/NaN exponent bits are all ones, so the unsigned hexadecimal form is
    // always exactly the 16 digits the dump spelling requires.
    SmallString<32> bits;
    value.bitcastToAPInt().toString(bits, 16, false, false, false);
    return "pl._dump.float64('" + std::string(bits.begin(), bits.end()) + "')";
  }
  std::ostringstream oss;
  oss << std::setprecision(std::numeric_limits<double>::max_digits10) << value.convertToDouble();
  std::string text = oss.str();
  if (text.find('.') == std::string::npos && text.find('e') == std::string::npos &&
      text.find('E') == std::string::npos) {
    text += ".0";
  }
  return text;
}

/// Renders a constant scalar operand as `pl.const(value, dtype)` source
/// text: the raw `arith.constant` has no emitpy printer, and a bare
/// Python literal would default to float64/int semantics instead of the
/// operand's dtype. Accepts every spelling the fixpoint may present —
/// arith.constant, pypto.constant, and the emitpy pl.const call the
/// constant pattern lowers it to. Non-constant scalars return nullopt.
static std::optional<std::string> constScalarText(Value value) {
  // A pypto.constant carries the Python literal text directly; the DSL
  // parser only keeps a pl.const call a compile-time constant when it is
  // written inline at the use site, so the emitpy form must spell it out
  // here rather than reference a bound pl.const statement.
  if (auto pyptoConst = value.getDefiningOp<pypto::ConstantOp>()) {
    auto dtype = resultDtypeName(value.getType());
    if (!dtype) {
      return std::nullopt;
    }
    return "pl.const(" + pyptoConst.getValue().str() + ", " + *dtype + ")";
  }
  // When the constant pattern has already run, the value is an emitpy
  // pl.const call; recover the literal from its opaque args.
  if (auto call = value.getDefiningOp<emitpy::CallOpaqueOp>();
      call && call.getCallee() == "pl.const" && call->getNumOperands() == 0) {
    auto args = call.getArgs();
    if (args && args->size() == 2 && isa<emitpy::OpaqueAttr>((*args)[0]) && isa<emitpy::OpaqueAttr>((*args)[1])) {
      return "pl.const(" + cast<emitpy::OpaqueAttr>((*args)[0]).getValue().str() + ", " +
             cast<emitpy::OpaqueAttr>((*args)[1]).getValue().str() + ")";
    }
    return std::nullopt;
  }
  auto constOp = value.getDefiningOp<arith::ConstantOp>();
  if (!constOp) {
    return std::nullopt;
  }
  std::optional<std::string> text;
  if (auto floatAttr = dyn_cast<FloatAttr>(constOp.getValue())) {
    text = floatToPythonText(floatAttr.getValue());
  } else if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
    if (!intAttr.getType().isInteger(1)) {
      text = intToPythonText(intAttr.getValue());
    }
  }
  if (!text) {
    return std::nullopt;
  }
  auto dtype = resultDtypeName(value.getType());
  if (!dtype) {
    return std::nullopt;
  }
  return "pl.const(" + *text + ", " + *dtype + ")";
}

/// Extracts the constant integer of an index operand, or nullopt when the
/// operand is a runtime value. Stage one keeps index constants as
/// `arith.constant`; this pass rewrites them into `emitpy.literal`, and
/// patterns run in arbitrary order, so both spellings are accepted.
static std::optional<int64_t> constIndexValue(Value idx) {
  if (auto constOp = idx.getDefiningOp<arith::ConstantOp>()) {
    auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue());
    if (!intAttr) {
      return std::nullopt;
    }
    return intAttr.getInt();
  }
  if (auto literalOp = idx.getDefiningOp<emitpy::LiteralOp>()) {
    int64_t value;
    if (!llvm::to_integer(literalOp.getValue(), value)) {
      return std::nullopt;
    }
    return value;
  }
  return std::nullopt;
}

/// Builds the `[i0, i1, ...]` offsets argument for pl.load/pl.store.
/// Constant-only offsets render directly as an opaque list literal; dynamic
/// offsets become operand references (IntegerAttr of index type) and the
/// index values are appended to `operands`, matching the call_opaque
/// argument protocol used by the vector-to-emitpy lowering.
static Attribute buildOffsetsArg(ConversionPatternRewriter &rewriter, ValueRange offsets,
                                 SmallVectorImpl<Value> &operands) {
  bool allConstant = llvm::all_of(offsets, [](Value offset) { return constIndexValue(offset).has_value(); });
  if (allConstant) {
    std::string text = "[";
    bool first = true;
    for (Value offset : offsets) {
      if (!first) {
        text += ", ";
      }
      first = false;
      text += std::to_string(*constIndexValue(offset));
    }
    text += "]";
    return rewriter.getAttr<emitpy::OpaqueAttr>(text);
  }
  SmallVector<Attribute> items;
  for (Value offset : offsets) {
    operands.push_back(offset);
    items.push_back(rewriter.getIndexAttr(operands.size() - 1));
  }
  return rewriter.getArrayAttr(items);
}

/// Prepends a constant leading unit dimension to a list-valued call
/// argument: `"[a, b]"` becomes `"[1, a, b]"`, and an operand-reference
/// list becomes `[1, <refs...>]`. The Python printer renders mixed lists
/// of literal text and operand references natively, so the InCore 2-D
/// sandwich can share the operand-protocol builders below.
static Attribute prependLeadingUnit(ConversionPatternRewriter &rewriter, Attribute arg) {
  if (auto opaque = dyn_cast<emitpy::OpaqueAttr>(arg)) {
    StringRef text = opaque.getValue();
    return rewriter.getAttr<emitpy::OpaqueAttr>("[1, " + text.substr(1).str());
  }
  SmallVector<Attribute> items{rewriter.getAttr<emitpy::OpaqueAttr>("1")};
  auto list = cast<ArrayAttr>(arg).getValue();
  items.append(list.begin(), list.end());
  return rewriter.getArrayAttr(items);
}

/// The reduce-kind suffix shared by the `pl.row_*` / `pl.col_*` families.
static StringRef reduceKindSuffix(pypto::ReduceKind kind) {
  switch (kind) {
    case pypto::ReduceKind::sum:
      return "sum";
    case pypto::ReduceKind::prod:
      return "prod";
    case pypto::ReduceKind::min:
      return "min";
    case pypto::ReduceKind::max:
      return "max";
  }
  return "";
}

/// The axis prefix of the `pl.row_*` / `pl.col_*` families: `row` folds the
/// last axis, `col` the first one.
static StringRef reduceAxisPrefix(pypto::ReduceAxis axis) {
  switch (axis) {
    case pypto::ReduceAxis::row:
      return "row_";
    case pypto::ReduceAxis::col:
      return "col_";
  }
  return "";
}

/// Renders the opaque PyPTO annotation `wrapper[[shape], dtype]` for a
/// statically known shape, e.g. `pl.Tensor[[512], pl.FP32]`.
static Type pyptoShapedOpaque(MLIRContext *ctx, ArrayRef<int64_t> shape, Type elemType, StringRef wrapper) {
  auto dtype = pyptoDtypeName(elemType);
  if (!dtype) {
    return Type();
  }
  std::string text;
  llvm::raw_string_ostream rso(text);
  rso << wrapper << "[" << shapeToPythonListText(shape) << ", " << *dtype << "]";
  rso.flush();
  return emitpy::OpaqueType::get(ctx, text);
}

static Type pyptoShapedOpaque(MLIRContext *ctx, ShapedType type, StringRef wrapper) {
  if (!type.hasStaticShape()) {
    return Type();
  }
  return pyptoShapedOpaque(ctx, type.getShape(), type.getElementType(), wrapper);
}

/// Renders the opaque PyPTO annotation `pl.Scalar[dtype]`.
static Type pyptoScalarOpaque(MLIRContext *ctx, Type type) {
  auto dtype = pyptoDtypeName(type);
  if (!dtype) {
    return Type();
  }
  std::string text;
  llvm::raw_string_ostream rso(text);
  rso << "pl.Scalar[" << *dtype << "]";
  rso.flush();
  return emitpy::OpaqueType::get(ctx, text);
}

/// The PyPTO annotation of a function parameter: tensors carry
/// `pl.Tensor[[shape], dtype]`, scalars `pl.Scalar[dtype]`.
static Type pyptoAnnotation(MLIRContext *ctx, Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    return pyptoShapedOpaque(ctx, shaped, "pl.Tensor");
  }
  if (isa<FloatType>(type) || isa<IntegerType>(type) || isa<IndexType>(type)) {
    return pyptoScalarOpaque(ctx, type);
  }
  return Type();
}

/// Converts `!pypto.tile<elem, [shape]>` into the opaque PyPTO annotation
/// `!emitpy.opaque<"pl.Tile[[shape], dtype]">`: this is the single place
/// where the tile model is encoded as a Python-side annotation string.
class PyptoToEmitPyTypeConverter : public TypeConverter {
 public:
  PyptoToEmitPyTypeConverter() {
    // Fallback first: the framework tries conversions in reverse order of
    // registration, so the identity fallback must be added before the
    // tile-specific one (mirrors NPUVectorToVector.cpp).
    addConversion([](Type type) { return type; });
    // Returns `std::nullopt` (not an empty Type) when the element dtype has
    // no annotation spelling, so the framework falls back to the identity
    // conversion above: a null return is a hard failure and would leave
    // e.g. `!pypto.tile<i1, ...>` (cmp results) unconvertible.
    addConversion([](pypto::TileType type) -> std::optional<Type> {
      // A `?` extent cannot be spelled in the annotation; dynamic tiles
      // keep their source type, which the Python translator accepts for
      // call_opaque results (as it already does for dynamic vector tiles).
      if (llvm::any_of(type.getShape(), [](int64_t dim) { return ShapedType::isDynamic(dim); })) {
        return type;
      }
      auto dtype = pyptoDtypeName(type.getElementType());
      if (!dtype) {
        return std::nullopt;
      }
      std::string text;
      llvm::raw_string_ostream rso(text);
      rso << "pl.Tile[" << shapeToPythonListText(type.getShape()) << ", " << *dtype << "]";
      rso.flush();
      return emitpy::OpaqueType::get(type.getContext(), text);
    });
  }
};

//===----------------------------------------------------------------------===//
// Generic positional-call patterns
//===----------------------------------------------------------------------===//

/// Rewrites an op into `emitpy.call_opaque` with the given callee and all
/// operands passed positionally, e.g.
/// `pypto.add %a, %b` -> `%r = pl.add(a, b)`.
/// Covers the elementwise binaries/unaries and the scalar combines.
template <typename SourceOp>
class OpToCallOpaquePattern : public OpConversionPattern<SourceOp> {
 public:
  OpToCallOpaquePattern(TypeConverter &typeConverter, MLIRContext *context, StringRef callee)
      : OpConversionPattern<SourceOp>(typeConverter, context), callee(callee) {}

  LogicalResult matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = this->getTypeConverter()->convertType(op->getResult(0).getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, callee, adaptor.getOperands());
    return success();
  }

 private:
  StringRef callee;
};

/// Bound GM-to-L1 windows; PyPTO retains responsibility for L0 tiling.
class MatmulEmitter {
 public:
  MatmulEmitter(ConversionPatternRewriter &rewriter, pypto::MatmulOp op)
      : rewriter(rewriter),
        loc(op.getLoc()),
        outputType(op.getResult().getType()),
        lhsType(op.getLhs().getType()),
        rhsType(op.getRhs().getType()) {}

  Value emit(Value lhs, Value rhs, Value init) {
    Value output =
      call("pl.create_tensor", outputType, {},
           {opaque(shapeToPythonListText(outputType.getShape())), opaque(*resultDtypeName(outputType))}, {"", "dtype"});
    auto rows = loop(0, outputType.getDimSize(0), true);
    Value m = rows.getBody().front().getArgument(0);
    auto columns = loop(0, outputType.getDimSize(1), true);
    Value n = columns.getBody().front().getArgument(0);
    auto scope = rewriter.create<emitpy::WithOp>(loc, "pl.at(level=pl.Level.CORE_GROUP)");
    rewriter.createBlock(&scope.getBody());
    emitBlock(output, lhs, rhs, init, m, n);
    rewriter.setInsertionPointAfter(rows);
    return output;
  }

 private:
  static constexpr int64_t kTile = 64;
  ConversionPatternRewriter &rewriter;
  Location loc;
  RankedTensorType outputType, lhsType, rhsType;

  Attribute opaque(StringRef text) { return rewriter.getAttr<emitpy::OpaqueAttr>(text); }

  Value integer(int64_t value) {
    return rewriter.create<emitpy::LiteralOp>(loc, rewriter.getIndexType(), std::to_string(value));
  }

  RankedTensorType blockType(Type element) { return RankedTensorType::get({kTile, kTile}, element); }

  Value call(StringRef callee, Type type, ValueRange operands, ArrayRef<Attribute> args = {},
             ArrayRef<StringRef> keywords = {}) {
    SmallVector<Attribute> names;
    std::transform(keywords.begin(), keywords.end(), std::back_inserter(names),
                   [&](StringRef keyword) { return rewriter.getStringAttr(keyword); });
    return rewriter
      .create<emitpy::CallOpaqueOp>(loc, type, callee, operands,
                                    args.empty() ? ArrayAttr() : rewriter.getArrayAttr(args),
                                    names.empty() ? ArrayAttr() : rewriter.getArrayAttr(names))
      .getResult(0);
  }

  emitpy::ForOp loop(int64_t lower, int64_t upper, bool parallel = false) {
    auto result = rewriter.create<emitpy::ForOp>(loc, integer(lower), integer(upper), integer(kTile),
                                                 parallel ? rewriter.getUnitAttr() : UnitAttr(), IntegerAttr());
    rewriter.createBlock(&result.getBody(), {}, {rewriter.getIndexType()}, {loc});
    return result;
  }

  Value paddedLoad(Value source, RankedTensorType type, Value row, Value column) {
    auto window = blockType(type.getElementType());
    SmallVector<Value> operands{source};
    Attribute offsets = buildOffsetsArg(rewriter, ValueRange{row, column}, operands);
    Value block = call("pl.slice", window, operands,
                       {rewriter.getIndexAttr(0), opaque("[64, 64]"), offsets, opaque("0"), opaque("True")},
                       {"", "", "", "pad_value", "clamp"});
    // Expansion initializes padded K positions and makes them valid for the Cube.
    return call("pl.fillpad_expand", window, block, {rewriter.getIndexAttr(0), opaque("[64, 64]")}, {"", ""});
  }

  Value load(Value source, RankedTensorType type, Value row, Value column) {
    if (type.getDimSize(0) % kTile == 0 && type.getDimSize(1) % kTile == 0) {
      return rewriter.create<emitpy::TensorSliceOp>(loc, blockType(type.getElementType()), source,
                                                    ValueRange{row, column});
    }
    return paddedLoad(source, type, row, column);
  }

  Value castTo(Value source, Type element) {
    if (cast<RankedTensorType>(source.getType()).getElementType() == element) return source;
    auto type = RankedTensorType::get(cast<RankedTensorType>(source.getType()).getShape(), element);
    return call("pl.cast", type, source,
                {rewriter.getIndexAttr(0), opaque(*resultDtypeName(type)), rewriter.getStringAttr("rint")},
                {"", "", "mode"});
  }

  Value validExtent(int64_t size, Value offset) {
    if (size <= kTile || size % kTile == 0) return integer(std::min(size, kTile));
    Value remaining = call("subi", rewriter.getIndexType(), {integer(size), offset});
    return call("pl.min", rewriter.getIndexType(), {integer(kTile), remaining});
  }

  Value finish(Value accumulator, Value init, Value m, Value n) {
    if (init) {
      Value initial = load(init, outputType, m, n);
      initial = castTo(initial, cast<RankedTensorType>(accumulator.getType()).getElementType());
      accumulator = call("pl.add", accumulator.getType(), {accumulator, initial});
    }
    Value result = castTo(accumulator, outputType.getElementType());
    if (outputType.getDimSize(0) % kTile == 0 && outputType.getDimSize(1) % kTile == 0) return result;
    if (result == accumulator && !init) {
      // Materialize a local Vec tile before changing a loop result's valid shape.
      result = call("pl.add", result.getType(), result, {rewriter.getIndexAttr(0), opaque("0")}, {"", ""});
    }
    return call("pl.set_validshape", result.getType(),
                {result, validExtent(outputType.getDimSize(0), m), validExtent(outputType.getDimSize(1), n)});
  }

  void emitBlock(Value output, Value lhs, Value rhs, Value init, Value m, Value n) {
    Type element =
      isa<FloatType>(outputType.getElementType()) ? Type(rewriter.getF32Type()) : Type(rewriter.getI32Type());
    auto type = blockType(element);
    Value firstA = load(lhs, lhsType, m, integer(0));
    Value firstB = load(rhs, rhsType, integer(0), n);
    Value accumulator =
      call("pl.matmul", type, {firstA, firstB},
           {rewriter.getIndexAttr(0), rewriter.getIndexAttr(1), opaque(*resultDtypeName(type))}, {"", "", "out_dtype"});
    if (lhsType.getDimSize(1) > kTile) {
      auto reduction = loop(kTile, lhsType.getDimSize(1));
      Value k = reduction.getBody().front().getArgument(0);
      Value a = load(lhs, lhsType, m, k);
      Value b = load(rhs, rhsType, k, n);
      Value next = call("pl.matmul_acc", type, {accumulator, a, b});
      rewriter.create<emitpy::AssignOp>(loc, accumulator, next);
      rewriter.setInsertionPointAfter(reduction);
    }
    Value result = finish(accumulator, init, m, n);
    Value target =
      rewriter.create<emitpy::TensorSliceOp>(loc, blockType(outputType.getElementType()), output, ValueRange{m, n});
    rewriter.create<emitpy::AssignOp>(loc, target, result);
  }
};

class MatmulOpPattern : public OpConversionPattern<pypto::MatmulOp> {
 public:
  using OpConversionPattern<pypto::MatmulOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto lhs = op.getLhs().getType(), rhs = op.getRhs().getType(), type = op.getResult().getType();
    if (lhs.getRank() != 2 || rhs.getRank() != 2 || type.getRank() != 2 || !lhs.hasStaticShape() ||
        !rhs.hasStaticShape() || !type.hasStaticShape()) {
      return rewriter.notifyMatchFailure(op, "matmul tiling requires static 2D tensors");
    }
    if (!resultDtypeName(type)) return rewriter.notifyMatchFailure(op, "matmul result has no PyPTO dtype");
    if (lhs.getDimSize(0) <= 0 || lhs.getDimSize(1) <= 0 || rhs.getDimSize(1) <= 0) {
      return rewriter.notifyMatchFailure(op, "matmul tiling requires positive dimensions");
    }
    MatmulEmitter emitter(rewriter, op);
    Value result = emitter.emit(adaptor.getLhs(), adaptor.getRhs(), adaptor.getAccumulator());
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Rewrites `pypto.select` into `pl.tile.select`: the runtime's composite
/// synthesizes the architecture-defined scratch tile, so no scratch is
/// materialized here and dynamic result shapes are legal. A constant
/// scalar branch rides inline as `pl.const(...)` text — the composite
/// materializes it with `tile.full`, which demands a literal, and the
/// raw `arith.constant` has no emitpy printer.
class SelectOpPattern : public OpConversionPattern<pypto::SelectOp> {
 public:
  using OpConversionPattern<pypto::SelectOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::SelectOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    auto isTile = [](Value value) { return isa<ShapedType, pypto::TileType>(value.getType()); };
    // Fast path: every operand tile-typed is a plain positional call,
    // byte-identical to the generic pattern.
    if (llvm::all_of(op->getOperands(), isTile)) {
      rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.tile.select", adaptor.getOperands());
      return success();
    }
    // Scalar-branch path: a constant branch inlines as pl.const(...) text —
    // the DSL parser keeps a pl.const a compile-time constant only when it
    // appears inline at the call site, so a referenced constant statement
    // would arrive as a runtime Var, which the composite cannot materialize.
    // Anything else is a runtime scalar, likewise rejected.
    SmallVector<Value> operands;
    SmallVector<Attribute> args;
    SmallVector<Operation *> inlinedDefs;
    auto converted = adaptor.getOperands();
    for (auto [value, convertedValue] : llvm::zip(op->getOperands(), converted)) {
      if (isTile(value)) {
        args.push_back(rewriter.getIndexAttr(operands.size()));
        operands.push_back(convertedValue);
        continue;
      }
      if (auto text = constScalarText(value)) {
        args.push_back(rewriter.getAttr<emitpy::OpaqueAttr>(*text));
        inlinedDefs.push_back(value.getDefiningOp());
        continue;
      }
      return rewriter.notifyMatchFailure(op, "scalar select branch must be a constant");
    }
    if (operands.size() < 2) {
      return rewriter.notifyMatchFailure(op, "select needs at least one tile branch");
    }
    SmallVector<Attribute> keywords(3, rewriter.getStringAttr(""));
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.tile.select", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    // Constants consumed inline as text leave their raw arith.constant
    // dead; drop them so the translator never has to print them.
    for (Operation *def : inlinedDefs) {
      if (def->use_empty()) {
        rewriter.eraseOp(def);
      }
    }
    return success();
  }
};

/// Callee for a scalar arith op: the operation's own name minus the
/// dialect prefix ("arith.addi" -> "addi"), so the emitpy IR spells scalar
/// math with the arith mnemonic itself instead of a parallel `util_*`
/// pseudo-callee family.
template <typename ArithOp>
static StringRef scalarArithCallee() {
  return ArithOp::getOperationName().split('.').second;
}

/// Registers one OpToCallOpaquePattern per scalar arith op, with the
/// callee derived from each op's name (no hand-spelled callee strings).
template <typename... ArithOps>
static void addScalarArithPatterns(RewritePatternSet &patterns, TypeConverter &typeConverter) {
  (patterns.add<OpToCallOpaquePattern<ArithOps>>(typeConverter, patterns.getContext(), scalarArithCallee<ArithOps>()),
   ...);
}

//===----------------------------------------------------------------------===//
// Stage-one survivors: scalar pseudo-callees and index constants
//===----------------------------------------------------------------------===//

/// Scalar comparison pseudo-callees, indexed by comparison kind
/// (0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge) — the arith predicate mnemonics
/// with signed/unsigned collapsed. The PyPTO runtime's `pl.cmp`
/// accepts Tensor/Tile operands only, so scalar comparisons (e.g. the
/// cmp/div/select chains of the built-in affine floordiv lowering) go
/// through these pseudo-callees, which the Python translator prints as
/// infix comparisons that the PyPTO parser maps onto ir.lt etc.
static StringRef scalarCmpCalleeFor(unsigned cmpTypeCode) {
  static const StringRef callees[] = {"eq", "ne", "lt", "le", "gt", "ge"};
  return cmpTypeCode < std::size(callees) ? callees[cmpTypeCode] : StringRef();
}

/// Comparison kind codes shared with the pypto.cmp predicate values:
/// 0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge. Signed and unsigned integer
/// predicates collapse onto the same kind; the runtime treats index math
/// as signed.
static std::optional<unsigned> cmpTypeCodeFor(arith::CmpIPredicate p) {
  switch (p) {
    case arith::CmpIPredicate::eq:
      return 0u;
    case arith::CmpIPredicate::ne:
      return 1u;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      return 2u;
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      return 3u;
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::ugt:
      return 4u;
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::uge:
      return 5u;
  }
  return std::nullopt;
}

static std::optional<unsigned> cmpTypeCodeFor(arith::CmpFPredicate p) {
  switch (p) {
    case arith::CmpFPredicate::OEQ:
      return 0u;
    case arith::CmpFPredicate::ONE:
    case arith::CmpFPredicate::UNE:
      return 1u;
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::ULT:
      return 2u;
    case arith::CmpFPredicate::OLE:
    case arith::CmpFPredicate::ULE:
      return 3u;
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::UGT:
      return 4u;
    case arith::CmpFPredicate::OGE:
    case arith::CmpFPredicate::UGE:
      return 5u;
    default:
      // The remaining NaN-sensitive predicates (UEQ, ONE-with-NaN) have no
      // infix counterpart: torch-mlir lowers plain comparisons onto the
      // unordered spellings, which differ only on NaN operands.
      return std::nullopt;
  }
}

/// Rewrites a scalar `arith.cmpi`/`arith.cmpf` (kept by stage one) onto
/// the infix comparison pseudo-callees: `pl.cmp` has no scalar overload.
/// Tile comparisons were rewritten to `pypto.cmp` by stage one and lower
/// through CmpOpPattern instead.
template <typename SourceOp>
class ArithCmpPattern : public OpConversionPattern<SourceOp> {
 public:
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto code = cmpTypeCodeFor(op.getPredicate());
    if (!code) {
      return rewriter.notifyMatchFailure(op, "comparison predicate has no infix counterpart");
    }
    StringRef callee = scalarCmpCalleeFor(*code);
    if (callee.empty()) {
      return rewriter.notifyMatchFailure(op, "unknown comparison kind");
    }
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, op->getResult(0).getType(), callee, op->getOperands());
    return success();
  }
};

/// Rewrites the index constants kept by stage one (they feed
/// `emitpy.subscript` etc. and stay index-typed) into `emitpy.literal`.
class IndexConstantOpPattern : public OpConversionPattern<arith::ConstantOp> {
 public:
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<IndexType>(op.getType())) {
      return rewriter.notifyMatchFailure(op, "not an index constant");
    }
    auto intAttr = dyn_cast<IntegerAttr>(op.getValue());
    if (!intAttr) {
      return rewriter.notifyMatchFailure(op, "unsupported index constant");
    }
    auto text = intToPythonText(intAttr.getValue());
    if (!text) {
      return rewriter.notifyMatchFailure(op, "unsupported index constant");
    }
    rewriter.replaceOpWithNewOp<emitpy::LiteralOp>(op, rewriter.getIndexType(), *text);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Structured control flow
//===----------------------------------------------------------------------===//

/// Rewrites `pypto.spmd` into `emitpy.spmd_scope` one-to-one: stage one
/// already resolved the multi-core grid (core count, body, block index),
/// so this stage only retargets the op onto its emitpy spelling.
class SpmdOpPattern : public OpConversionPattern<pypto::SpmdOp> {
 public:
  using OpConversionPattern<pypto::SpmdOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::SpmdOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto spmd = rewriter.create<emitpy::SpmdScopeOp>(op.getLoc(), op.getCoreNum());
    rewriter.inlineRegionBefore(op.getBody(), spmd.getBody(), spmd.getBody().end());
    rewriter.replaceOp(op, spmd);
    return success();
  }
};

/// Rewrites `pypto.range` into `emitpy.for` (emitted as
/// `for <iv> in pl.range(lb, ub, step)`): the per-core tile loop. Stage
/// one already resolved the loop, so this is a direct retargeting.
class LocalAssignOpPattern : public OpConversionPattern<pypto::AssignOp> {
 public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(pypto::AssignOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value value = adaptor.getValue();
    if (auto valid = op->getAttrOfType<IntegerAttr>("valid_size")) {
      auto tile = cast<pypto::TileType>(op.getDest().getType());
      int64_t size = tile.getShape().back();
      Type rowType = getTypeConverter()->convertType(
        pypto::TileType::get(rewriter.getContext(), tile.getElementType(), {1, size}));
      auto opaque = [&](StringRef text) { return emitpy::OpaqueAttr::get(rewriter.getContext(), text); };
      std::string shape = "[1, " + std::to_string(size) + "]";
      std::string validShape = "[1, " + std::to_string(valid.getInt()) + "]";
      auto call = [&](StringRef name, Type type, Value input, ArrayRef<Attribute> args,
                      ArrayRef<Attribute> keywords) -> Value {
        return rewriter.create<emitpy::CallOpaqueOp>(op.getLoc(), type, name, ValueRange{input},
                 rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords)).getResult(0);
      };
      value = call("pl.reshape", rowType, value, {rewriter.getIndexAttr(0), opaque(shape)},
                   {rewriter.getStringAttr(""), rewriter.getStringAttr("")});
      value = call("pl.slice", rowType, value,
                   {rewriter.getIndexAttr(0), opaque(shape), opaque("[0, 0]"), opaque(validShape),
                    opaque("pl.PadValue.null")},
                   {rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr(""),
                    rewriter.getStringAttr("valid_shape"), rewriter.getStringAttr("pad_value")});
      value = call("pl.reshape", adaptor.getDest().getType(), value,
                   {rewriter.getIndexAttr(0), opaque("[" + std::to_string(size) + "]")},
                   {rewriter.getStringAttr(""), rewriter.getStringAttr("")});
    }
    rewriter.replaceOpWithNewOp<emitpy::AssignOp>(op, adaptor.getDest(), value);
    return success();
  }
};

class ScalarIfPattern : public OpConversionPattern<scf::IfOp> {
 public:
  using OpConversionPattern<scf::IfOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    if (op.getNumResults()) return failure();
    auto guard = rewriter.create<emitpy::IfOp>(op.getLoc(), "{}", ValueRange{adaptor.getCondition()});
    for (auto [source, dest] : llvm::zip(op->getRegions(), guard->getRegions())) {
      if (source.empty()) continue;
      rewriter.eraseOp(source.front().getTerminator());
      rewriter.inlineRegionBefore(source, dest, dest.end());
    }
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename LoopOp>
class CountedLoopPattern : public OpConversionPattern<LoopOp> {
 public:
  using OpConversionPattern<LoopOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(LoopOp op, typename LoopOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    IntegerAttr stage;
    if constexpr (std::is_same_v<LoopOp, pypto::PipelineOp>) {
      stage = op.getStageAttr();
    }
    auto loop = rewriter.create<emitpy::ForOp>(op.getLoc(), adaptor.getLowerBound(), adaptor.getUpperBound(),
                                               adaptor.getStep(), UnitAttr(), stage);
    rewriter.inlineRegionBefore(op.getBody(), loop.getBody(), loop.getBody().end());
    rewriter.replaceOp(op, loop);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Constant and allocation producers
//===----------------------------------------------------------------------===//

/// Materializes expanded, initialized padding through the native tile operation.
class FillPadExpandOpPattern : public OpConversionPattern<pypto::FillPadExpandOp> {
 public:
  using OpConversionPattern<pypto::FillPadExpandOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::FillPadExpandOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto tile = dyn_cast<pypto::TileType>(op.getResult().getType());
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!tile || !resultType) return rewriter.notifyMatchFailure(op, "expected a static PyPTO tile");
    SmallVector<Attribute> args{
      rewriter.getIndexAttr(0),
      rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(tile.getShape())),
      rewriter.getAttr<emitpy::OpaqueAttr>("pl.PadValue." + op.getPadValue().str())};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""),
                                    rewriter.getStringAttr("pad_value")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.tile.fillpad_expand",
        ValueRange{adaptor.getSource()}, rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

/// Rewrites `pypto.constant` into `pl.const(value, dtype)`: the value is
/// the Python literal text; the dtype keeps scalars from defaulting to
/// Python int/float64 semantics.
class ConstantOpPattern : public OpConversionPattern<pypto::ConstantOp> {
 public:
  using OpConversionPattern<pypto::ConstantOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::ConstantOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto dtype = resultDtypeName(op.getResult().getType());
    if (!dtype) {
      return rewriter.notifyMatchFailure(op, "constant type has no PyPTO dtype");
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Attribute> args{rewriter.getAttr<emitpy::OpaqueAttr>(op.getValue()),
                                rewriter.getAttr<emitpy::OpaqueAttr>(*dtype)};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.const", ValueRange{},
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

/// Rewrites `pypto.tile_full` into `pl.tile.full(shape, dtype, value)`:
/// a statically shaped result carries the shape in its type; a dynamic
/// result carries one extent operand per dimension (constants fold into
/// the list literal, runtime bounds become operand references, exactly
/// like offsets).
/// Materialize non-finite floats through integer bits: PTOAS accepts integer
/// literals, but rejects bare inf/nan floating-point literals.
static std::optional<APInt> nonFiniteTileBits(StringRef text, Type elementType) {
  auto floating = dyn_cast<FloatType>(elementType);
  if (!floating || !text.consume_front("pl._dump.float64('") || !text.consume_back("')")) {
    return std::nullopt;
  }
  uint64_t rawBits;
  if (text.size() != 16 || text.getAsInteger(16, rawBits)) return std::nullopt;
  APFloat value(APFloat::IEEEdouble(), APInt(64, rawBits));
  if (value.isFinite()) return std::nullopt;
  bool losesInfo = false;
  value.convert(floating.getFloatSemantics(), APFloat::rmNearestTiesToEven, &losesInfo);
  return value.bitcastToAPInt();
}

// A non-finite select literal materializes a full tile. Keep a single-use
// splat in its consuming loop so main and tail tiles can reuse Vec storage.
static bool sinkSelectSplat(pypto::TileFullOp full) {
  if (!full->hasOneUse()) return false;
  Operation *user = *full->getUsers().begin();
  if (!isa<pypto::SelectOp>(user) || !full->getBlock()->findAncestorOpInBlock(*user) ||
      full->getBlock() == user->getBlock())
    return false;
  auto tile = dyn_cast<pypto::TileType>(full.getResult().getType());
  if (!tile || !nonFiniteTileBits(full.getValue(), tile.getElementType())) return false;
  full->moveBefore(user);
  return true;
}

// Place a full tile just before its consuming range. This separates main
// and tail lifetimes while keeping the fill outside the consuming loop.
static void placeLoopSplats(func::FuncOp func) {
  SmallVector<pypto::TileFullOp> splats;
  func.walk([&](pypto::TileFullOp full) { splats.push_back(full); });
  for (auto full : splats) {
    if (sinkSelectSplat(full) || full->use_empty()) continue;
    auto users = full->getUsers();
    Block *body = (*users.begin())->getBlock();
    if (!llvm::all_of(users, [body](Operation *user) { return user->getBlock() == body; })) {
      continue;
    }
    Operation *range = body->getParentOp();
    if (!isa<pypto::RangeOp>(range)) continue;
    Operation *ancestor = range;
    while (ancestor->getBlock() != full->getBlock() && isa_and_nonnull<pypto::RangeOp>(ancestor->getParentOp())) {
      ancestor = ancestor->getParentOp();
    }
    if (ancestor->getBlock() == full->getBlock() && full->isBeforeInBlock(ancestor)) full->moveBefore(range);
  }
}

class TileFullOpPattern : public OpConversionPattern<pypto::TileFullOp> {
 public:
  using OpConversionPattern<pypto::TileFullOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::TileFullOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // The result keeps the source type during the staged migration, so it
    // is either a `!pypto.tile<...>` (TileType is not a ShapedType) or
    // the original vector/npuvector type; both spell the element type
    // and, when static, the shape.
    Type sourceType = op.getResult().getType();
    Type elementType;
    SmallVector<int64_t> staticShape;
    bool hasStaticShape = false;
    if (auto tile = dyn_cast<pypto::TileType>(sourceType)) {
      elementType = tile.getElementType();
      if (!llvm::any_of(tile.getShape(), [](int64_t dim) { return ShapedType::isDynamic(dim); })) {
        staticShape = SmallVector<int64_t>(tile.getShape());
        hasStaticShape = true;
      }
    } else if (auto shaped = dyn_cast<ShapedType>(sourceType)) {
      elementType = shaped.getElementType();
      if (shaped.hasStaticShape()) {
        staticShape = SmallVector<int64_t>(shaped.getShape());
        hasStaticShape = true;
      }
    } else {
      return rewriter.notifyMatchFailure(op, "tile_full result must be shaped");
    }
    auto dtype = pyptoDtypeName(elementType);
    if (!dtype) {
      return rewriter.notifyMatchFailure(op, "element type has no PyPTO dtype");
    }
    Type resultType = getTypeConverter()->convertType(sourceType);
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> fullOperands;
    Attribute shapeArg;
    if (adaptor.getOperands().empty()) {
      if (!hasStaticShape) {
        return rewriter.notifyMatchFailure(op, "tile_full without extents must be statically shaped");
      }
      shapeArg = rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(staticShape));
    } else {
      shapeArg = buildOffsetsArg(rewriter, adaptor.getOperands(), fullOperands);
    }
    // PTOAS requires the fill scalar type to match the tile element type.
    // A bare Python literal would otherwise be inferred independently from
    // the tile dtype, for example as FP32 for an FP16 tile.
    std::string fillValue = op.getValue().str();
    if (!StringRef(fillValue).starts_with("pl.const(")) {
      // PyPTO preserves the Python literal kind when emitting arith.constant.
      StringRef digits(fillValue);
      if (digits.starts_with("-") || digits.starts_with("+")) digits = digits.drop_front();
      if (isa<FloatType>(elementType) && !digits.empty() && digits.find_first_not_of("0123456789") == StringRef::npos) {
        fillValue += ".0";
      }
      fillValue = "pl.const(" + fillValue + ", " + *dtype + ")";
    }
    SmallVector<Attribute> args{shapeArg, rewriter.getAttr<emitpy::OpaqueAttr>(*dtype),
                                rewriter.getAttr<emitpy::OpaqueAttr>(fillValue)};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    if (auto bits = nonFiniteTileBits(op.getValue(), elementType)) {
      Type integer = rewriter.getIntegerType(bits->getBitWidth());
      Type integerTile;
      if (auto tile = dyn_cast<pypto::TileType>(sourceType)) {
        integerTile = pypto::TileType::get(rewriter.getContext(), integer, tile.getShape());
      } else {
        auto shaped = cast<ShapedType>(sourceType);
        integerTile = shaped.clone(shaped.getShape(), integer);
      }
      args[1] = rewriter.getAttr<emitpy::OpaqueAttr>(*pyptoDtypeName(integer));
      args[2] = rewriter.getAttr<emitpy::OpaqueAttr>(
        "pl.const(" + *intToPythonText(*bits) + ", " + *pyptoDtypeName(integer) + ")");
      Value full = rewriter.create<emitpy::CallOpaqueOp>(
        op.getLoc(), getTypeConverter()->convertType(integerTile), "pl.tile.full", ValueRange(fullOperands),
        rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords)).getResult(0);
      rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(
        op, resultType, "pl.reinterpret_view", ValueRange{full},
        rewriter.getArrayAttr({rewriter.getIndexAttr(0), rewriter.getAttr<emitpy::OpaqueAttr>(*dtype)}),
        rewriter.getArrayAttr({rewriter.getStringAttr(""), rewriter.getStringAttr("")}));
      return success();
    }
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.tile.full", ValueRange(fullOperands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

/// Rewrites `pypto.create_tile` into `pl.create_tile(shape, dtype=...,
/// target_memory=pl.MemorySpace.Vec)`: an uninitialized scratch tile in
/// vector-local memory.
class CreateTileOpPattern : public OpConversionPattern<pypto::CreateTileOp> {
 public:
  using OpConversionPattern<pypto::CreateTileOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::CreateTileOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto tile = llvm::cast<pypto::TileType>(op.getResult().getType());
    if (llvm::any_of(tile.getShape(), [](int64_t dim) { return ShapedType::isDynamic(dim); })) {
      return rewriter.notifyMatchFailure(op, "pl.create_tile requires a statically shaped result");
    }
    auto dtype = pyptoDtypeName(tile.getElementType());
    if (!dtype) {
      return rewriter.notifyMatchFailure(op, "element type has no PyPTO dtype");
    }
    Type resultType = getTypeConverter()->convertType(tile);
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Attribute> args{rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(tile.getShape())),
                                rewriter.getAttr<emitpy::OpaqueAttr>(*dtype),
                                rewriter.getAttr<emitpy::OpaqueAttr>("pl.MemorySpace.Vec")};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr("dtype"),
                                    rewriter.getStringAttr("target_memory")};
    auto allocation =
      rewriter.create<emitpy::CallOpaqueOp>(op.getLoc(), resultType, "pl.create_tile", ValueRange{},
                                            rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    ValueRange valid = adaptor.getValidExtents();
    if (valid.empty()) {
      rewriter.replaceOp(op, allocation.getResult(0));
      return success();
    }
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.set_validshape",
                                                      ValueRange{allocation.getResult(0), valid[0], valid[1]});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// View ops
//===----------------------------------------------------------------------===//

/// The unit attribute tagging a `pl.slice` call that copies its whole
/// source at zero offsets: an identity slice to fold post-conversion.
static constexpr StringLiteral kIdentitySliceAttr = "emitpy.identity_slice";

/// Decides whether the slice window needs a trailing unit dim bridged up
/// to the source rank. The generic case is a window one rank below the
/// source; the special case is a row-axis reduction whose raw keepdim
/// result lost the trailing axis. The reduction pattern already appends
/// a `pl.reshape` collapsing the raw keepdim value when the scratch tile
/// shape is static. Once the slice source flows through that reshape it
/// matches the window rank, so the trailing-unit bridge only applies to
/// the raw keepdim value.
static bool sliceNeedsTrailingUnit(Value source, Value convertedSource, bool addLeadingUnit,
                                   ArrayRef<int64_t> srcShape, ArrayRef<int64_t> window) {
  bool addTrailingUnit = !addLeadingUnit && srcShape.size() == window.size() + 1;
  if (!addTrailingUnit) {
    if (auto reduction = source.getDefiningOp<pypto::ReductionOp>()) {
      addTrailingUnit = !addLeadingUnit && reduction.getAxis() == pypto::ReduceAxis::row &&
                        srcShape.size() == window.size();
      if (addTrailingUnit) {
        if (auto sourceCall = convertedSource.getDefiningOp<emitpy::CallOpaqueOp>();
            sourceCall && sourceCall.getCallee() == "pl.reshape") {
          addTrailingUnit = false;
        }
      }
    }
  }
  return addTrailingUnit;
}

/// Detects the foldable identity slice: a full-shape static window at
/// zero offsets with no dropped axes.
static bool isIdentitySlice(pypto::SliceOp op, ArrayRef<int64_t> srcShape, ArrayRef<int64_t> window,
                            ArrayRef<Value> offsets) {
  bool identity = srcShape.size() == window.size() && window.size() == offsets.size();
  for (size_t i = 0; identity && i < srcShape.size(); ++i) {
    identity &= !ShapedType::isDynamic(srcShape[i]) && srcShape[i] == window[i];
  }
  identity &= llvm::all_of(offsets, [](Value offset) { return constIndexValue(offset) == std::optional<int64_t>(0); });
  if (auto dropDims = op.getDropDims()) {
    identity &= dropDims->empty();
  }
  return identity;
}

/// Rewrites `pypto.slice` into `pl.slice(src, [window], [offsets],
/// drop_dims=[...])`: the window is full-rank over the source with unit
/// dims standing in for rank-reducing drops. A full-shape window at zero
/// offsets with no dropped axes selects the whole tile and must fold
/// away: `pl.slice` reallocates to the window (a valid bound), which
/// would shrink the padded allocation the producing read made (7024 ->
/// 7016) and desynchronize same-shape combines against the dynamic side.
/// The fold lives here rather than in VectorToPypto because the slice
/// also bridges the static source type to the dynamic result type that
/// the elementwise consumers' strict same-shape check demands. Folding
/// in-pattern is only possible when the replacement keeps the result
/// type; the static-to-dynamic bridge does not, and replaceOp across it
/// would demand a type materialization the converter does not provide.
/// Such identity slices are emitted as ordinary `pl.slice` calls tagged
/// `kIdentitySliceAttr` and folded once conversion has finished
/// (foldIdentitySliceCalls).
class SliceOpPattern : public OpConversionPattern<pypto::SliceOp> {
 public:
  using OpConversionPattern<pypto::SliceOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::SliceOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<int64_t> srcShape;
    if (auto tile = dyn_cast<pypto::TileType>(op.getSource().getType())) {
      srcShape = llvm::to_vector(tile.getShape());
    } else if (auto shaped = dyn_cast<ShapedType>(op.getSource().getType())) {
      srcShape = llvm::to_vector(shaped.getShape());
    }
    ArrayRef<int64_t> window = op.getWindow();
    SmallVector<int64_t> adjustedWindow(window.begin(), window.end());
    SmallVector<int64_t> adjustedDropDims;
    // Only bridge a 1-D window up to a 2-D source: the leading unit picks a
    // row out of the source. A 1-D window over a 1-D source needs no rank
    // bridging (and the 2-D window would be rejected by the runtime).
    bool addLeadingUnit = window.size() == 1 && srcShape.size() == window.size() + 1;
    if (addLeadingUnit) {
      adjustedWindow.insert(adjustedWindow.begin(), 1);
      adjustedDropDims.push_back(0);
      window = adjustedWindow;
    }
    bool addTrailingUnit =
      sliceNeedsTrailingUnit(op.getSource(), adaptor.getSource(), addLeadingUnit, srcShape, window);
    if (addTrailingUnit) {
      adjustedWindow.push_back(1);
      adjustedDropDims.push_back(static_cast<int64_t>(window.size()));
      window = adjustedWindow;
    }
    SmallVector<Value> adjustedOffsets(adaptor.getOffsets().begin(), adaptor.getOffsets().end());
    if (addLeadingUnit || addTrailingUnit) {
      Value zero = rewriter.create<emitpy::LiteralOp>(op.getLoc(), rewriter.getIndexType(), "0");
      if (addLeadingUnit) {
        adjustedOffsets.insert(adjustedOffsets.begin(), zero);
      } else {
        adjustedOffsets.push_back(zero);
      }
    }
    bool identity = isIdentitySlice(op, srcShape, window, adjustedOffsets);
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    // The fold must compare in the converted (emitpy) domain: the source
    // operand is already an opaque value while the slice result is still
    // typed statically, so the raw types never match.
    if (identity && resultType && resultType == adaptor.getSource().getType()) {
      rewriter.replaceOp(op, adaptor.getSource());
      return success();
    }
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    Attribute offsetsArg = buildOffsetsArg(rewriter, adjustedOffsets, operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0),
                                rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(window)),
                                offsetsArg};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    if (auto dropDims = op.getDropDims()) {
      if (!dropDims->empty()) {
        args.push_back(rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(*dropDims)));
        keywords.push_back(rewriter.getStringAttr("drop_dims"));
      }
    } else if (!adjustedDropDims.empty()) {
      args.push_back(rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(adjustedDropDims)));
      keywords.push_back(rewriter.getStringAttr("drop_dims"));
    }
    emitpy::CallOpaqueOp call = rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(
        op, resultType, "pl.slice", ValueRange(operands), rewriter.getArrayAttr(args),
        rewriter.getArrayAttr(keywords));
    if (identity) {
      call->setAttr(kIdentitySliceAttr, rewriter.getUnitAttr());
    }
    return success();
  }
};

/// Spells a shape-list call argument: a fully static list becomes a
/// Python list literal, while extents carrying dynamic (`?`) dimensions
/// go through the operand protocol -- the ShapedType sentinel cannot be
/// spelled as an annotation. `operands` is the growing call operand list
/// the protocol appends references to.
static Attribute shapeListArg(bool staticList, ArrayRef<int64_t> shape, ValueRange extents,
                              SmallVectorImpl<Value> &operands, ConversionPatternRewriter &rewriter) {
  if (staticList) {
    return rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(shape));
  }
  return buildOffsetsArg(rewriter, extents, operands);
}

static bool matchesStaticShape(ValueRange extents, ArrayRef<int64_t> shape) {
  if (extents.empty()) return true;
  if (extents.size() != shape.size()) return false;
  return llvm::all_of(llvm::zip(extents, shape), [](auto dim) {
    auto [extent, bound] = dim;
    auto constant = extent.template getDefiningOp<arith::ConstantIndexOp>();
    return constant && constant.value() == bound;
  });
}

static bool isIdentityTileView(pypto::ReshapeOp op, ArrayRef<int64_t> shape) {
  return shape.size() == 2 && op.getSource().getType() == op.getResult().getType() &&
         !llvm::any_of(shape, ShapedType::isDynamic) && matchesStaticShape(op.getExtents(), shape);
}

static bool isFreshFullTileView(pypto::ReshapeOp op, Value source, ArrayRef<int64_t> shape) {
  auto full = op.getSource().getDefiningOp<pypto::TileFullOp>();
  auto allocation = source.getDefiningOp<emitpy::CallOpaqueOp>();
  return allocation && allocation.getCallee() == "pl.tile.full" && full &&
         full->getBlock() == op->getBlock() && full->hasOneUse() &&
         matchesStaticShape(full.getExtents(), shape);
}

static bool needsRankTwoSlice(pypto::ReshapeOp op, ArrayRef<int64_t> shape) {
  return shape.size() == 1 && (op->getParentOfType<pypto::SpmdOp>() || op->getParentOfType<emitpy::SpmdScopeOp>());
}

/// Rewrites `pypto.reshape` into `pl.reshape(src, [shape])`. Handles both
/// the spike tile form and the pipeline form, where the intermediate
/// layer keeps the source result type (vector/memref) until this stage.
/// Dynamically shaped results carry per-dimension `extents` (the op's own
/// model, mirroring `pypto.tile_full`); their shape list mixes literals
/// and operand references the same way load offsets do.
class ReshapeOpPattern : public OpConversionPattern<pypto::ReshapeOp> {
 public:
  using OpConversionPattern<pypto::ReshapeOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::ReshapeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<int64_t> shape;
    if (auto tile = dyn_cast<pypto::TileType>(op.getResult().getType())) {
      shape = llvm::to_vector(tile.getShape());
    } else if (auto shaped = dyn_cast<ShapedType>(op.getResult().getType())) {
      shape = llvm::to_vector(shaped.getShape());
    } else {
      return rewriter.notifyMatchFailure(op, "reshape result must be a shaped type");
    }
    bool dynamic = llvm::any_of(shape, [](int64_t dim) { return ShapedType::isDynamic(dim); });
    if (dynamic && adaptor.getExtents().size() != shape.size()) {
      return rewriter.notifyMatchFailure(op, "dynamic reshape needs one extent per result dimension");
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    // A dynamic result takes its shape list from the extents; so does a
    // static re-view, whose extents spell the physical allocation behind
    // the result type: `pl.reshape` conserves elements, so it must name
    // the physical extent of every dimension, never the (smaller) valid
    // result shape. The identity fallback keeps the npuvector/memref
    // spelling; a `?` extent cannot be spelled as an annotation, and the
    // Python translator accepts the source type for call_opaque results
    // (as it does for dynamic loads).
    bool staticShapeList = !dynamic && adaptor.getExtents().empty();
    Attribute shapeArg = shapeListArg(staticShapeList, shape, adaptor.getExtents(), operands, rewriter);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), shapeArg};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    if (adaptor.getValidExtents().empty()) {
      rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.reshape", ValueRange(operands),
                                                        rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
      return success();
    }
    if (adaptor.getValidExtents().size() != shape.size()) {
      return rewriter.notifyMatchFailure(op, "reshape valid extents must match the result rank");
    }
    // The InCore backend requires a `pl.slice` offset tuple to carry at
    // least (row, col) entries, while the DSL parser requires the offset
    // rank to equal the shape rank — a rank-1 valid-carrying slice has no
    // form that satisfies both. Inside an SPMD scope, sandwich the slice
    // between reshapes ([N] -> [1, N] -> slice -> [N]); out-of-core
    // kernels keep the plain rank-1 slice, which the runtime accepts.
    bool inCoreRankOne = needsRankTwoSlice(op, shape);
    SmallVector<int64_t> sliceShape = shape;
    Attribute firstShapeArg = shapeArg;
    Type sliceResultType = resultType;
    if (inCoreRankOne) {
      sliceShape.insert(sliceShape.begin(), 1);
      firstShapeArg = prependLeadingUnit(rewriter, shapeArg);
      // A static [1, N] spells as a fresh tile annotation; a `?` extent
      // keeps the tile type itself, which the Python translator accepts
      // for call_opaque results (as it already does for dynamic loads).
      sliceResultType = getTypeConverter()->convertType(
          pypto::TileType::get(getElementTypeOrSelf(op.getResult().getType()), sliceShape));
    }
    Value sliceSource = adaptor.getSource();
    bool identity = isIdentityTileView(op, shape);
    if (identity && isFreshFullTileView(op, sliceSource, shape)) {
      // A fresh full owns its buffer. Narrow it in place so its valid dimensions
      // use the same runtime representation as a TSEL destination.
      rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(
          op, resultType, "pl.set_validshape",
          ValueRange{sliceSource, adaptor.getValidExtents()[0], adaptor.getValidExtents()[1]});
      return success();
    }
    if (!(identity && op.getSource().getDefiningOp<pypto::FillPadExpandOp>())) {
      sliceSource =
        rewriter
          .create<emitpy::CallOpaqueOp>(op.getLoc(), sliceResultType, "pl.reshape", ValueRange(operands),
                                        rewriter.getArrayAttr({rewriter.getIndexAttr(0), firstShapeArg}),
                                        rewriter.getArrayAttr({rewriter.getStringAttr(""), rewriter.getStringAttr("")}))
          .getResult(0);
    }
    SmallVector<Value> sliceOperands{sliceSource};
    // The slice window carries the physical (padded) extent of every result
    // dimension, exactly like the `shapes` argument of a dynamic load. The
    // reshape result type may hold `?` dims whose ShapedType sentinel must
    // not leak into the emitted text, so dynamic windows go through the
    // operand protocol (buildOffsetsArg) instead of a shape literal. Build
    // it before the valid-shape argument: operand references are indices
    // into the growing call operand list.
    // Same rule as the opening reshape: the slice window must carry the
    // physical extent of every dimension, so it can narrow the padded
    // allocation back down to the valid region.
    Attribute windowArg = shapeListArg(staticShapeList, sliceShape, adaptor.getExtents(),
                                       sliceOperands, rewriter);
    if (inCoreRankOne) {
      windowArg = prependLeadingUnit(rewriter, windowArg);
    }
    SmallVector<int64_t> zeroShape(sliceShape.size(), 0);
    Attribute zeroOffsets = rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(zeroShape));
    Attribute validArg = buildOffsetsArg(rewriter, adaptor.getValidExtents(), sliceOperands);
    if (inCoreRankOne) {
      validArg = prependLeadingUnit(rewriter, validArg);
    }
    args[1] = windowArg;
    args.push_back(zeroOffsets);
    args.push_back(validArg);
    keywords.push_back(rewriter.getStringAttr(""));
    keywords.push_back(rewriter.getStringAttr("valid_shape"));
    auto sliced = rewriter.create<emitpy::CallOpaqueOp>(op.getLoc(), sliceResultType, "pl.slice",
                                                        ValueRange(sliceOperands), rewriter.getArrayAttr(args),
                                                        rewriter.getArrayAttr(keywords));
    if (!inCoreRankOne) {
      rewriter.replaceOp(op, sliced.getResult(0));
      return success();
    }
    // Close the sandwich: [1, N] -> [N]. The rank-1 shape list is spelled
    // on a fresh call so dynamic operand references index the closing
    // reshape's own operand list, not the opening one.
    SmallVector<Value> finalOperands{sliced.getResult(0)};
    // The closing reshape re-views the full physical window, so it takes
    // the extents like the opening one.
    Attribute finalShapeArg = shapeListArg(!dynamic && adaptor.getExtents().empty(), shape, adaptor.getExtents(),
                                           finalOperands, rewriter);
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.reshape", ValueRange(finalOperands),
                                                      rewriter.getArrayAttr({rewriter.getIndexAttr(0), finalShapeArg}),
                                                      rewriter.getArrayAttr({rewriter.getStringAttr(""),
                                                                             rewriter.getStringAttr("")}));
    return success();
  }
};

/// Rewrites `pypto.transpose` into `pl.transpose(src, i, j)`.
class TransposeOpPattern : public OpConversionPattern<pypto::TransposeOp> {
 public:
  using OpConversionPattern<pypto::TransposeOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::TransposeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    SmallVector<Attribute> args{rewriter.getIndexAttr(0),
                                rewriter.getAttr<emitpy::OpaqueAttr>(std::to_string(op.getI())),
                                rewriter.getAttr<emitpy::OpaqueAttr>(std::to_string(op.getJ()))};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.transpose", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

class GatherMaskOpPattern : public OpConversionPattern<pypto::GatherMaskOp> {
 public:
  using OpConversionPattern<pypto::GatherMaskOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::GatherMaskOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    auto pattern = op.getMaskPattern();
    StringRef mask;
    switch (pattern) {
      case 1:
        mask = "pl.tile.MaskPattern.P0101";
        break;
      case 2:
        mask = "pl.tile.MaskPattern.P1010";
        break;
      case 3:
        mask = "pl.tile.MaskPattern.P0001";
        break;
      case 4:
        mask = "pl.tile.MaskPattern.P0010";
        break;
      case 5:
        mask = "pl.tile.MaskPattern.P0100";
        break;
      case 6:
        mask = "pl.tile.MaskPattern.P1000";
        break;
      case 7:
        mask = "pl.tile.MaskPattern.P1111";
        break;
      default:
        return rewriter.notifyMatchFailure(op, "unsupported gather mask pattern");
    }
    auto args = rewriter.getArrayAttr({rewriter.getIndexAttr(0), rewriter.getAttr<emitpy::OpaqueAttr>(mask)});
    auto keywords = rewriter.getArrayAttr({rewriter.getStringAttr(""), rewriter.getStringAttr("")});
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.tile.gather_mask",
                                                      ValueRange{adaptor.getSource()}, args, keywords);
    return success();
  }
};

/// Reinterpret the payload bits without a numeric cast.
class ReinterpretViewOpPattern : public OpConversionPattern<pypto::ReinterpretViewOp> {
 public:
  using OpConversionPattern<pypto::ReinterpretViewOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::ReinterpretViewOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto dtype = resultDtypeName(op.getResult().getType());
    if (!dtype) {
      return rewriter.notifyMatchFailure(op, "view type has no PyPTO dtype");
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), rewriter.getAttr<emitpy::OpaqueAttr>(*dtype)};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.reinterpret_view", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

/// Rewrites `pypto.cast` into `pl.cast(src, dtype, ...)`; the mode and
/// saturation_mode keywords appear only when the op names them.
class CastOpPattern : public OpConversionPattern<pypto::CastOp> {
 public:
  using OpConversionPattern<pypto::CastOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::CastOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    auto dtype = resultDtypeName(op.getResult().getType());
    if (!dtype) {
      return rewriter.notifyMatchFailure(op, "cast target has no PyPTO dtype");
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), rewriter.getAttr<emitpy::OpaqueAttr>(*dtype)};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    if (auto mode = op.getMode()) {
      args.push_back(rewriter.getAttr<emitpy::OpaqueAttr>("\"" + mode->str() + "\""));
      keywords.push_back(rewriter.getStringAttr("mode"));
    }
    if (auto saturationMode = op.getSaturationMode()) {
      args.push_back(rewriter.getAttr<emitpy::OpaqueAttr>("\"" + saturationMode->str() + "\""));
      keywords.push_back(rewriter.getStringAttr("saturation_mode"));
    }
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.cast", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Comparison
//===----------------------------------------------------------------------===//

/// Rewrites `pypto.cmp` into `pl.cmp(lhs, rhs, cmp_type=code)`: the enum
/// values already match the PyPTO comparison codes. A scalar rhs lowers
/// onto the tile-scalar `pl.tile.cmps` form instead; a constant scalar
/// rides inline as `pl.const(...)` text (the raw `arith.constant` has no
/// emitpy printer), while a runtime scalar stays an operand reference.
class CmpOpPattern : public OpConversionPattern<pypto::CmpOp> {
 public:
  using OpConversionPattern<pypto::CmpOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::CmpOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    bool scalarRhs = !isa<ShapedType, pypto::TileType>(op.getRhs().getType());
    SmallVector<Value> operands{adaptor.getLhs(), adaptor.getRhs()};
    SmallVector<Attribute> args{
      rewriter.getIndexAttr(0), rewriter.getIndexAttr(1),
      rewriter.getAttr<emitpy::OpaqueAttr>(std::to_string(static_cast<uint32_t>(op.getPredicate())))};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""),
                                    rewriter.getStringAttr("cmp_type")};
    if (scalarRhs) {
      if (auto text = constScalarText(op.getRhs())) {
        args[1] = rewriter.getAttr<emitpy::OpaqueAttr>(*text);
        operands.pop_back();
      }
    }
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, scalarRhs ? "pl.tile.cmps" : "pl.cmp",
                                                      ValueRange(operands), rewriter.getArrayAttr(args),
                                                      rewriter.getArrayAttr(keywords));
    // A constant consumed inline as text leaves the raw arith.constant
    // dead; drop it so the translator never has to print it.
    if (auto constOp = op.getRhs().getDefiningOp<arith::ConstantOp>(); constOp && constOp->use_empty()) {
      rewriter.eraseOp(constOp);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Reduction and scalar IO
//===----------------------------------------------------------------------===//

// A row-sum scratch tile can be larger than the data tile.
static Type getReductionAllocationType(pypto::ReductionOp op) {
  auto input = dyn_cast<pypto::TileType>(op.getVector().getType());
  if (op.getKind() == pypto::ReduceKind::sum && op.getAxis() == pypto::ReduceAxis::row && input &&
      input.getRank() == 2 && input.hasStaticShape()) {
    return input;
  }
  return op.getScratch().getType();
}

/// Rewrites `pypto.reduction` into `pl.row_<kind>(vector, scratch)` /
/// `pl.col_<kind>(vector, scratch)`: a keepdim in-place fold of the last
/// (row) or first (col) axis, working in the scratch tile. The keepdim raw
/// value (`[..., 1]` / `[1, ...]`) is reshaped back down to the collapsed
/// result rank when the scratch tile carries the statically allocated
/// extents; scalar results (full reductions read their surviving `[i, 0]`
/// partials straight out of the keepdim value) and dynamically shaped
/// results keep the raw call.
class ReductionOpPattern : public OpConversionPattern<pypto::ReductionOp> {
 public:
  using OpConversionPattern<pypto::ReductionOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::ReductionOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    StringRef prefix = reduceAxisPrefix(op.getAxis());
    StringRef suffix = reduceKindSuffix(op.getKind());
    if (prefix.empty() || suffix.empty()) {
      return rewriter.notifyMatchFailure(op, "reduction kind/axis has no PyPTO counterpart");
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    std::string callee = "pl." + prefix.str() + suffix.str();

    SmallVector<int64_t> collapsed;
    if (auto shapedResult = dyn_cast<ShapedType>(op.getResult().getType())) {
      auto allocation = dyn_cast<pypto::TileType>(getReductionAllocationType(op));
      if (allocation && allocation.hasStaticShape() && shapedResult.getRank() + 1 == allocation.getRank()) {
        collapsed = llvm::to_vector(allocation.getShape());
        collapsed.erase(collapsed.begin() + (op.getAxis() == pypto::ReduceAxis::row ? collapsed.size() - 1 : 0));
      }
    }
    if (collapsed.empty()) {
      rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, callee,
                                                        ValueRange{adaptor.getVector(), adaptor.getScratch()});
      return success();
    }

    SmallVector<int64_t> keepdim = collapsed;
    if (op.getAxis() == pypto::ReduceAxis::row) {
      keepdim.push_back(1);
    } else {
      keepdim.insert(keepdim.begin(), 1);
    }
    Type keepdimType = getTypeConverter()->convertType(
        pypto::TileType::get(op.getContext(), getElementTypeOrSelf(op.getResult().getType()), keepdim));
    if (!keepdimType) {
      rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, callee,
                                                        ValueRange{adaptor.getVector(), adaptor.getScratch()});
      return success();
    }
    auto raw = rewriter.create<emitpy::CallOpaqueOp>(op.getLoc(), keepdimType, callee,
                                                     ValueRange{adaptor.getVector(), adaptor.getScratch()});
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(
        op, resultType, "pl.reshape", raw.getResult(0),
        rewriter.getArrayAttr({rewriter.getIndexAttr(0),
                               rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(collapsed))}),
        rewriter.getArrayAttr({rewriter.getStringAttr(""), rewriter.getStringAttr("")}));
    return success();
  }
};

/// Rewrites `pypto.read` into `pl.read(src, [indices])`: constant
/// coordinates render as a Python index list, loop-dependent ones become
/// operand references (the same protocol load/store offsets use).
class ReadOpPattern : public OpConversionPattern<pypto::ReadOp> {
 public:
  using OpConversionPattern<pypto::ReadOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::ReadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    Attribute indicesArg = buildOffsetsArg(rewriter, adaptor.getIndices(), operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), indicesArg};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.read", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

/// Rewrites `pypto.write` into `pl.write(dest, [offsets], value)`.
class WriteOpPattern : public OpConversionPattern<pypto::WriteOp> {
 public:
  using OpConversionPattern<pypto::WriteOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::WriteOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> operands{adaptor.getDest(), adaptor.getValue()};
    Attribute offsetsArg = buildOffsetsArg(rewriter, adaptor.getOffsets(), operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), offsetsArg, rewriter.getIndexAttr(1)};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.create<emitpy::CallOpaqueOp>(op.getLoc(), TypeRange{}, "pl.write", ValueRange(operands),
                                          rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Tile movement between tensor memory and cores
//===----------------------------------------------------------------------===//

/// Rewrites `pypto.load` into `pl.load`. Statically shaped results emit
/// the 3-argument form `pl.load(src, [offsets], [shape])`; dynamic loads
/// emit the 4-argument form `pl.load(src, [offsets], [shapes], [valid])`
/// with the per-dimension allocation bounds and valid extents the op
/// carries. The dispatch follows the op's own model (paddedShapes
/// present), not the result type: pipeline-form loads keep the source
/// result type (vector/npuvector), only spike IR carries tile types.
class LoadOpPattern : public OpConversionPattern<pypto::LoadOp> {
 public:
  using OpConversionPattern<pypto::LoadOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::LoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (op.getPaddedShapes().empty()) {
      return rewriteStaticRead(op, adaptor, rewriter);
    }
    return rewriteDynamicRead(op, adaptor, rewriter);
  }

 private:
  LogicalResult rewriteStaticRead(pypto::LoadOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const {
    SmallVector<int64_t> shape;
    if (auto tile = dyn_cast<pypto::TileType>(op.getResult().getType())) {
      shape = llvm::to_vector(tile.getShape());
    } else if (auto shaped = dyn_cast<ShapedType>(op.getResult().getType())) {
      shape = llvm::to_vector(shaped.getShape());
    } else {
      return rewriter.notifyMatchFailure(op, "load result must be a shaped type");
    }
    if (llvm::any_of(shape, [](int64_t dim) { return ShapedType::isDynamic(dim); })) {
      return rewriter.notifyMatchFailure(op, "static load result must have a static shape");
    }
    // A rank-reduced load (source rank > tile rank) drops leading source
    // dimensions; the offsets still address every source dimension, and
    // pl.load requires offsets and shapes to share the source's coordinate
    // system -- pad the tile's shape with leading ones up to the source
    // rank. The reshape restoring the tile's physical rank is inserted by
    // convert-vector-to-pypto right after the load.
    if (auto srcType = dyn_cast<ShapedType>(op.getSource().getType())) {
      if (srcType.getRank() > shape.size()) {
        shape.insert(shape.begin(), srcType.getRank() - shape.size(), 1);
      }
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "tile element type has no PyPTO dtype");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    Attribute offsetsArg = buildOffsetsArg(rewriter, adaptor.getOffsets(), operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), offsetsArg,
                                rewriter.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(shape))};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.load", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }

  LogicalResult rewriteDynamicRead(pypto::LoadOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const {
    ValueRange paddedShapes = adaptor.getPaddedShapes();
    ValueRange validExtents = adaptor.getValidExtents();
    if (validExtents.size() != paddedShapes.size()) {
      return rewriter.notifyMatchFailure(op, "dynamic load needs per-dimension padded/valid extents");
    }
    // Constant allocation bounds may already have refined the result to a
    // static Tile. Convert that type just like the non-padded load path;
    // genuinely dynamic tiles retain the type converter's dynamic form.
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "tile element type has no PyPTO dtype");
    }
    SmallVector<Value> operands{adaptor.getSource()};
    Attribute offsetsArg = buildOffsetsArg(rewriter, adaptor.getOffsets(), operands);
    Attribute shapesArg = buildOffsetsArg(rewriter, paddedShapes, operands);
    Attribute validArg = buildOffsetsArg(rewriter, validExtents, operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), offsetsArg, shapesArg, validArg};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr(""),
                                    rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.load", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

/// Rewrites `pypto.store` into `pl.store(t, [o...], dest)`; offsets may
/// be loop-dependent.
class StoreOpPattern : public OpConversionPattern<pypto::StoreOp> {
 public:
  using OpConversionPattern<pypto::StoreOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> operands{adaptor.getValue(), adaptor.getDest()};
    Attribute offsetsArg = buildOffsetsArg(rewriter, adaptor.getOffsets(), operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), offsetsArg, rewriter.getIndexAttr(1)};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""), rewriter.getStringAttr("")};
    rewriter.create<emitpy::CallOpaqueOp>(op.getLoc(), TypeRange{}, "pl.store", ValueRange(operands),
                                          rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    rewriter.eraseOp(op);
    return success();
  }
};

class AssembleOpPattern : public OpConversionPattern<pypto::AssembleOp> {
 public:
  using OpConversionPattern<pypto::AssembleOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(pypto::AssembleOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "result type has no emitpy counterpart");
    }
    SmallVector<Value> operands{adaptor.getTarget(), adaptor.getSource()};
    SmallVector<Value> offsets(adaptor.getOffsets());
    if (offsets.size() == 1) {
      offsets.insert(offsets.begin(), rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0));
    }
    Attribute offsetsArg = buildOffsetsArg(rewriter, offsets, operands);
    SmallVector<Attribute> args{rewriter.getIndexAttr(0), rewriter.getIndexAttr(1), offsetsArg};
    SmallVector<Attribute> keywords{rewriter.getStringAttr(""), rewriter.getStringAttr(""),
                                   rewriter.getStringAttr("")};
    rewriter.replaceOpWithNewOp<emitpy::CallOpaqueOp>(op, resultType, "pl.assemble", ValueRange(operands),
                                                      rewriter.getArrayAttr(args), rewriter.getArrayAttr(keywords));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Kernel finalization (pipeline form)
//===----------------------------------------------------------------------===//

/// The emitpy.out_args attribute set by the vector-to-pypto stage: the
/// indices of parameters used in the PyPTO out-parameter model.
static constexpr StringLiteral kOutArgsAttr = "emitpy.out_args";

/// The emitpy.pypto_kernel attribute set by the vector-to-pypto stage: it
/// marks a function lowered through the two-stage pipeline, as opposed to
/// hand-written spike IR.
static constexpr StringLiteral kPyptoKernelAttr = "emitpy.pypto_kernel";

/// Erases all dead operations, including those made dead by erasing others.
static void eraseDeadOps(func::FuncOp funcOp) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> dead;
    funcOp.walk([&](Operation *op) {
      if (op->getNumResults() != 0 && op->use_empty()) {
        dead.push_back(op);
      }
    });
    for (Operation *op : dead) {
      op->erase();
      changed = true;
    }
  }
}

/// Folds the `pl.slice` calls tagged `kIdentitySliceAttr` during
/// conversion. The tag marks slices whose window is the whole source at
/// zero offsets: keeping them would reallocate to the valid bound and
/// shrink the padded allocation the producing read made. The fold runs
/// after conversion because the slice bridges the static source type to
/// the dynamic result type, which replaceOp cannot do under the
/// conversion framework's materialization rules; plain call_opaque
/// operands carry no type constraints, so the uses simply move back to
/// the source operand.
static void foldIdentitySliceCalls(func::FuncOp funcOp) {
  SmallVector<emitpy::CallOpaqueOp> tagged;
  funcOp.walk([&](emitpy::CallOpaqueOp call) {
    if (call->hasAttr(kIdentitySliceAttr)) {
      tagged.push_back(call);
    }
  });
  for (emitpy::CallOpaqueOp call : tagged) {
    call.getResult(0).replaceAllUsesWith(call.getOperand(0));
    call.erase();
  }
}

/// Loads a tile parameter into the local (core) view: the entry block
/// argument becomes a `pl.load` of the annotated parameter.
static void loadTileParameter(OpBuilder &builder, BlockArgument arg, Type resultType, ArrayRef<int64_t> shape) {
  SmallVector<Attribute> loadArgs{
    builder.getIndexAttr(0),
    builder.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(SmallVector<int64_t>(shape.size(), 0))),
    builder.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(shape))};
  SmallVector<Attribute> loadKeywords{builder.getStringAttr(""), builder.getStringAttr(""), builder.getStringAttr("")};
  SmallVector<Value> loadOperands{arg};
  Value load = builder
                 .create<emitpy::CallOpaqueOp>(arg.getLoc(), resultType, "pl.load", ValueRange(loadOperands),
                                               builder.getArrayAttr(loadArgs), builder.getArrayAttr(loadKeywords))
                 .getResult(0);
  for (OpOperand &use : llvm::make_early_inc_range(arg.getUses())) {
    if (use.getOwner() == load.getDefiningOp()) {
      continue;
    }
    use.set(load);
  }
}

/// Keep the caller's [N] signature and give row stores a [1, N] view.
/// PyptoNormalizeTileRank may already have inserted the destination reshape.
static void createOutputRowView(OpBuilder &builder, BlockArgument arg, RankedTensorType type) {
  Value view;
  for (OpOperand &use : llvm::make_early_inc_range(arg.getUses())) {
    auto call = dyn_cast<emitpy::CallOpaqueOp>(use.getOwner());
    if (call && call.getCallee() == "pl.reshape") continue;
    if (!view) {
      auto row = RankedTensorType::get({1, type.getDimSize(0)}, type.getElementType());
      auto shape = builder.getAttr<emitpy::OpaqueAttr>(shapeToPythonListText(row.getShape()));
      view =
        builder
          .create<emitpy::CallOpaqueOp>(arg.getLoc(), row, "pl.reshape", ValueRange{arg},
                                        builder.getArrayAttr({builder.getIndexAttr(0), shape}),
                                        builder.getArrayAttr({builder.getStringAttr(""), builder.getStringAttr("")}))
          .getResult(0);
    }
    use.set(view);
  }
}

/// Rewrites the kernel signature into the PyPTO out-parameter model:
/// every parameter becomes an opaque annotation, vector results are
/// turned into out parameters (already folded by the vector-to-pypto
/// stage), and tile parameters get an explicit `pl.load` prologue.
static LogicalResult rewriteSignature(func::FuncOp funcOp, MLIRContext *ctx, ArrayRef<Type> originalInputs,
                                      PyptoToEmitPyTypeConverter &typeConverter) {
  Block &entry = funcOp.getBody().front();
  DenseSet<unsigned> outOnlyArgs;
  if (auto outList = funcOp->getAttrOfType<DenseI64ArrayAttr>(kOutArgsAttr)) {
    for (int64_t argNo : outList.asArrayRef()) {
      outOnlyArgs.insert(static_cast<unsigned>(argNo));
    }
  }
  SmallVector<Type> newInputs;
  OpBuilder builder(ctx);
  builder.setInsertionPointToStart(&entry);
  for (auto [idx, type] : llvm::enumerate(originalInputs)) {
    Type annotation = pyptoAnnotation(ctx, type);
    if (!annotation) {
      return funcOp->emitError("parameter ") << idx << " has no PyPTO annotation";
    }
    newInputs.push_back(annotation);
    BlockArgument arg = entry.getArgument(idx);
    arg.setType(annotation);
    if (outOnlyArgs.contains(static_cast<unsigned>(idx))) {
      if (auto tensor = dyn_cast<RankedTensorType>(type); tensor && tensor.getRank() == 1 && tensor.hasStaticShape()) {
        createOutputRowView(builder, arg, tensor);
      }
    }
    if (!arg.use_empty() && isa<pypto::TileType, VectorType, npuvector::NPUVectorType>(type)) {
      // Legacy vector types keep the pass converter's identity mapping.
      Type resultType = typeConverter.convertType(type);
      if (!resultType) {
        return funcOp->emitError("parameter ") << idx << " load result type has no emitpy counterpart";
      }
      auto tile = dyn_cast<pypto::TileType>(type);
      ArrayRef<int64_t> shape = tile ? tile.getShape() : cast<ShapedType>(type).getShape();
      loadTileParameter(builder, arg, resultType, shape);
    }
  }
  funcOp.setType(FunctionType::get(ctx, newInputs, {}));
  return success();
}

/// Strips the hacc.* bookkeeping attributes the pipeline attached to the
/// kernel and its parameters.
static void stripHaccAttrs(func::FuncOp funcOp) {
  auto isHaccAttr = [](NamedAttribute attr) { return attr.getName().strref().starts_with("hacc."); };
  SmallVector<StringAttr> toRemove;
  for (NamedAttribute attr : funcOp->getAttrs()) {
    if (isHaccAttr(attr)) {
      toRemove.push_back(attr.getName());
    }
  }
  for (StringAttr name : toRemove) {
    funcOp->removeAttr(name);
  }
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
    toRemove.clear();
    if (auto argAttrs = funcOp.getArgAttrDict(i)) {
      for (NamedAttribute attr : argAttrs.getValue()) {
        if (isHaccAttr(attr)) {
          toRemove.push_back(attr.getName());
        }
      }
    }
    for (StringAttr name : toRemove) {
      funcOp.removeArgAttr(i, name);
    }
  }
}

/// Registers the pypto arithmetic, comparison and select ops that lower to
/// emitpy.call_opaque "pl.*" helper calls.
static void populateCallOpaquePatterns(RewritePatternSet &patterns, TypeConverter &typeConverter) {
  patterns.add<OpToCallOpaquePattern<pypto::AddOp>>(typeConverter, patterns.getContext(), "pl.add");
  patterns.add<OpToCallOpaquePattern<pypto::SubOp>>(typeConverter, patterns.getContext(), "pl.sub");
  patterns.add<OpToCallOpaquePattern<pypto::MulOp>>(typeConverter, patterns.getContext(), "pl.mul");
  patterns.add<OpToCallOpaquePattern<pypto::DivOp>>(typeConverter, patterns.getContext(), "pl.div");
  // Row-broadcast binaries: the [rows, 1] row vector operand broadcasts
  // across the tile's columns at runtime.
  patterns.add<OpToCallOpaquePattern<pypto::RowExpandOp>>(typeConverter, patterns.getContext(), "pl.row_expand");
  patterns.add<OpToCallOpaquePattern<pypto::RowExpandAddOp>>(typeConverter, patterns.getContext(), "pl.row_expand_add");
  patterns.add<OpToCallOpaquePattern<pypto::RowExpandSubOp>>(typeConverter, patterns.getContext(), "pl.row_expand_sub");
  patterns.add<OpToCallOpaquePattern<pypto::RowExpandMulOp>>(typeConverter, patterns.getContext(), "pl.row_expand_mul");
  patterns.add<OpToCallOpaquePattern<pypto::RowExpandDivOp>>(typeConverter, patterns.getContext(), "pl.row_expand_div");
  // Column-broadcast binaries: the [1, cols] column vector operand
  // broadcasts across the tile's rows at runtime.
  patterns.add<OpToCallOpaquePattern<pypto::ColExpandOp>>(typeConverter, patterns.getContext(), "pl.col_expand");
  patterns.add<OpToCallOpaquePattern<pypto::ColExpandAddOp>>(typeConverter, patterns.getContext(), "pl.col_expand_add");
  patterns.add<OpToCallOpaquePattern<pypto::ColExpandSubOp>>(typeConverter, patterns.getContext(), "pl.col_expand_sub");
  patterns.add<OpToCallOpaquePattern<pypto::ColExpandMulOp>>(typeConverter, patterns.getContext(), "pl.col_expand_mul");
  patterns.add<OpToCallOpaquePattern<pypto::ColExpandDivOp>>(typeConverter, patterns.getContext(), "pl.col_expand_div");
  patterns.add<OpToCallOpaquePattern<pypto::FmodOp>>(typeConverter, patterns.getContext(), "pl.fmod");
  patterns.add<OpToCallOpaquePattern<pypto::MaximumOp>>(typeConverter, patterns.getContext(), "pl.maximum");
  patterns.add<OpToCallOpaquePattern<pypto::MinimumOp>>(typeConverter, patterns.getContext(), "pl.minimum");
  // Tile-scalar clamps: the runtime's TMAXS/TMINS take the scalar directly,
  // so no Vec buffer allocation rides on the constant bound.
  patterns.add<OpToCallOpaquePattern<pypto::MaximumsOp>>(typeConverter, patterns.getContext(), "pl.maximums");
  patterns.add<OpToCallOpaquePattern<pypto::MinimumsOp>>(typeConverter, patterns.getContext(), "pl.minimums");
  patterns.add<OpToCallOpaquePattern<pypto::AndOp>>(typeConverter, patterns.getContext(), "pl.and_");
  patterns.add<OpToCallOpaquePattern<pypto::OrOp>>(typeConverter, patterns.getContext(), "pl.or_");
  patterns.add<OpToCallOpaquePattern<pypto::XorOp>>(typeConverter, patterns.getContext(), "pl.xor");
  patterns.add<OpToCallOpaquePattern<pypto::ShlOp>>(typeConverter, patterns.getContext(), "pl.shl");
  patterns.add<OpToCallOpaquePattern<pypto::ShrOp>>(typeConverter, patterns.getContext(), "pl.shr");
  patterns.add<OpToCallOpaquePattern<pypto::NegOp>>(typeConverter, patterns.getContext(), "pl.neg");
  patterns.add<OpToCallOpaquePattern<pypto::AbsOp>>(typeConverter, patterns.getContext(), "pl.abs");
  patterns.add<OpToCallOpaquePattern<pypto::ExpOp>>(typeConverter, patterns.getContext(), "pl.exp");
  patterns.add<OpToCallOpaquePattern<pypto::LogOp>>(typeConverter, patterns.getContext(), "pl.log");
  patterns.add<OpToCallOpaquePattern<pypto::SqrtOp>>(typeConverter, patterns.getContext(), "pl.sqrt");
  patterns.add<OpToCallOpaquePattern<pypto::RsqrtOp>>(typeConverter, patterns.getContext(), "pl.rsqrt");
  patterns.add<OpToCallOpaquePattern<pypto::RecipOp>>(typeConverter, patterns.getContext(), "pl.recip");
  patterns.add<OpToCallOpaquePattern<pypto::SinOp>>(typeConverter, patterns.getContext(), "pl.sin");
  patterns.add<OpToCallOpaquePattern<pypto::CosOp>>(typeConverter, patterns.getContext(), "pl.cos");
  patterns.add<OpToCallOpaquePattern<pypto::MaxOp>>(typeConverter, patterns.getContext(), "pl.max");
  patterns.add<OpToCallOpaquePattern<pypto::MinOp>>(typeConverter, patterns.getContext(), "pl.min");
  patterns.add<SelectOpPattern>(typeConverter, patterns.getContext());
}

}  // namespace

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct ConvertPyptoToEmitPyPass : impl::ConvertPyptoToEmitPyBase<ConvertPyptoToEmitPyPass> {
  using impl::ConvertPyptoToEmitPyBase<ConvertPyptoToEmitPyPass>::ConvertPyptoToEmitPyBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<emitpy::EmitPyDialect, func::FuncDialect, arith::ArithDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    placeLoopSplats(funcOp);
    SmallVector<Type> originalInputs(funcOp.getArgumentTypes());
    PyptoToEmitPyTypeConverter typeConverter;
    ConversionTarget target(getContext());
    target.addIllegalDialect<pypto::PyptoDialect>();
    target.addLegalDialect<emitpy::EmitPyDialect>();
    // Stage-one survivors lowered here: the scalar arith arithmetic kept
    // by stage one (pypto is a tile dialect) onto infix pseudo-callees
    // named after the arith op itself (addi, floordivsi, select, ...),
    // and the index constants feeding subscripts and
    // `emitpy.for` bounds onto `emitpy.literal`. Stage one already
    // rewrote loops into PyPTO ops and preserved scalar scf.if guards.
    target.addDynamicallyLegalOp<arith::ConstantOp>([](arith::ConstantOp op) { return !isa<IndexType>(op.getType()); });
    target.addIllegalOp<arith::CmpIOp, arith::CmpFOp, arith::SelectOp>();
    target.addIllegalDialect<scf::SCFDialect>();
    // Tile-typed block arguments must be legalized together with their
    // signature, otherwise the conversion leaves dangling materializations.
    target.addDynamicallyLegalOp<func::FuncOp>(
      [&](func::FuncOp op) { return typeConverter.isSignatureLegal(op.getFunctionType()); });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) { return typeConverter.isLegal(op); });

    RewritePatternSet patterns(&getContext());
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    patterns.add<ConstantOpPattern, TileFullOpPattern, FillPadExpandOpPattern, CreateTileOpPattern, SliceOpPattern,
                 ReshapeOpPattern, TransposeOpPattern, GatherMaskOpPattern, ReinterpretViewOpPattern, CastOpPattern,
                 CmpOpPattern,
                 ReductionOpPattern, ReadOpPattern, WriteOpPattern, LoadOpPattern, StoreOpPattern, AssembleOpPattern,
                 MatmulOpPattern>(
      typeConverter, patterns.getContext());
    patterns.add<ScalarIfPattern, LocalAssignOpPattern, IndexConstantOpPattern, SpmdOpPattern,
                 CountedLoopPattern<pypto::RangeOp>, CountedLoopPattern<pypto::PipelineOp>>(typeConverter,
                                                                                            patterns.getContext());
    // Scalar comparisons kept by stage one lower onto the eq/ne/lt/le/gt/ge
    // pseudo-callees (`pl.cmp` has no scalar overload).
    patterns.add<ArithCmpPattern<arith::CmpIOp>, ArithCmpPattern<arith::CmpFOp>>(typeConverter, patterns.getContext());
    // Scalar arithmetic kept by stage one lowers onto call_opaque ops
    // named after the arith op itself (addi, subf, divsi, floordivsi,
    // remsi, select, ...), which the translator prints as Python
    // expressions. The DSL's `/` maps integer operands onto divi-style
    // truncated division (result stays integer) and floats onto divf.
    // Scalar integer remainders survive stage one as arith ops
    // (`pl.fmod` is tile-only).
    addScalarArithPatterns<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
                           arith::DivFOp, arith::DivSIOp, arith::SelectOp, arith::FloorDivSIOp, arith::RemSIOp,
                           arith::RemUIOp, arith::NegFOp>(patterns, typeConverter);
    // Scalar float math kept by stage one (pl.sqrt/pl.rsqrt/pl.log/pl.exp are
    // Tensor/Tile-only APIs) lowers onto the same pseudo-callee convention,
    // named after the math op itself; the translator routes the statement
    // forms through a 32-byte tile detour (pl.tile.full/muls/sqrt, pl.read),
    // since the scalar `** 0.5` spelling maps onto ir.pow, which the backend
    // evaluates incorrectly, and the runtime has no scalar log/exp at all.
    patterns.add<OpToCallOpaquePattern<math::SqrtOp>>(typeConverter, patterns.getContext(),
                                                      math::SqrtOp::getOperationName().split('.').second);
    patterns.add<OpToCallOpaquePattern<math::RsqrtOp>>(typeConverter, patterns.getContext(),
                                                      math::RsqrtOp::getOperationName().split('.').second);
    patterns.add<OpToCallOpaquePattern<math::LogOp>>(typeConverter, patterns.getContext(),
                                                      math::LogOp::getOperationName().split('.').second);
    patterns.add<OpToCallOpaquePattern<math::ExpOp>>(typeConverter, patterns.getContext(),
                                                      math::ExpOp::getOperationName().split('.').second);
    populateCallOpaquePatterns(patterns, typeConverter);

    if (failed(applyPartialConversion(funcOp, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Identity slices bridge the static-to-dynamic type change, so they
    // cannot fold in-pattern; fold the tagged `pl.slice` calls here, for
    // every function -- a spike function can carry the same bridge.
    foldIdentitySliceCalls(funcOp);

    // Pipeline form: the vector-to-pypto stage marks the kernel and
    // normalizes the I/O to the PyPTO out-parameter model; finish the
    // signature rewrite and cleanup. Hand-written spike IR carries no
    // marker and is emitted as-is.
    if (funcOp->getAttr(kPyptoKernelAttr)) {
      eraseDeadOps(funcOp);
      if (failed(rewriteSignature(funcOp, &getContext(), originalInputs, typeConverter))) {
        signalPassFailure();
        return;
      }
      stripHaccAttrs(funcOp);
    }
  }
};

}  // namespace mlir

std::unique_ptr<Pass> mlir::createPyptoToEmitPyConversionPass() { return std::make_unique<ConvertPyptoToEmitPyPass>(); }
