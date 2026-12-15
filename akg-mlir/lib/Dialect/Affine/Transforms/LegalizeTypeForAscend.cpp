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

#include "akg/Dialect/Affine/Transforms/LegalizeTypeForAscend.h"

#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "akg/Utils/Constants.h"
#include "akg/Utils/AnalysisForNpu.hpp"

namespace mlir {
#define GEN_PASS_DEF_LEGALIZETYPEFORASCEND
#define GEN_PASS_DECL_LEGALIZETYPEFORASCEND
#include "akg/Dialect/Affine/Passes.h.inc"

}  // namespace mlir

#define DEBUG_TYPE "legalize-type-for-ascend"

namespace mlir {
namespace {

// Helper function to convert i64 value to i32
// TruncIOp requires signless integer types, so we always produce signless i32.
// For signed/unsigned i64, the value is first bitcast to signless before trunci.
// Signedness is handled by ExtUIOp/ExtSIOp when storing back to i64 memref.
static Value convertToI32(OpBuilder &builder, Location loc, Value value) {
  Type valueType = value.getType();
  if (auto intTy = dyn_cast<IntegerType>(valueType)) {
    if (intTy.getWidth() == kI64BitWidth) {
      auto i32Type = builder.getI32Type();
      if (auto constantOp = value.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(constantOp.getValue())) {
          APInt i64Val = intAttr.getValue();
          APInt i32Val = i64Val.trunc(kI32BitWidth);
          return builder.create<arith::ConstantOp>(loc, i32Type, builder.getIntegerAttr(i32Type, i32Val));
        }
      }
      // TruncIOp only accepts signless integers; bitcast signed/unsigned to signless first
      Value truncInput = value;
      if (intTy.getSignedness() != IntegerType::Signless) {
        auto signlessI64 = builder.getIntegerType(kI64BitWidth);
        truncInput = builder.create<arith::BitcastOp>(loc, signlessI64, value);
      }
      return builder.create<arith::TruncIOp>(loc, i32Type, truncInput);
    }
  }
  return value;
}

// Helper function to convert bf16 value to f32
static Value convertToF32(OpBuilder &builder, Location loc, Value value) {
  Type valueType = value.getType();
  if (isa<BFloat16Type>(valueType)) {
    auto f32Type = builder.getF32Type();
    if (auto constantOp = value.getDefiningOp<arith::ConstantOp>()) {
      if (auto floatAttr = dyn_cast<FloatAttr>(constantOp.getValue())) {
        APFloat bf16Value = floatAttr.getValue();
        bool losesInfo = false;
        APFloat f32Value(bf16Value);
        f32Value.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &losesInfo);
        return builder.create<arith::ConstantOp>(loc, f32Type, FloatAttr::get(f32Type, f32Value));
      }
    }
    if (auto truncFOp = value.getDefiningOp<arith::TruncFOp>()) {
      if (isa<Float32Type>(truncFOp.getIn().getType())) {
        return truncFOp.getIn();
      }
    }
    return builder.create<arith::ExtFOp>(loc, f32Type, value);
  }
  if (isa<Float64Type>(valueType)) {
    auto f32Type = builder.getF32Type();
    if (auto constantOp = value.getDefiningOp<arith::ConstantOp>()) {
      if (auto floatAttr = dyn_cast<FloatAttr>(constantOp.getValue())) {
        APFloat f64Value = floatAttr.getValue();
        bool losesInfo = false;
        APFloat f32Value(f64Value);
        f32Value.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &losesInfo);
        return builder.create<arith::ConstantOp>(loc, f32Type, FloatAttr::get(f32Type, f32Value));
      }
    }
    if (auto extFOp = value.getDefiningOp<arith::ExtFOp>()) {
      if (isa<Float32Type>(extFOp.getIn().getType())) {
        return extFOp.getIn();
      }
    }
  }
  return value;
}

// Helper function to convert wider float value to bf16
static Value convertWideFPToBF16(OpBuilder &builder, Location loc, Value value) {
  Type valueType = value.getType();
  if (isa<Float32Type, Float64Type>(valueType)) {
    auto bf16Type = builder.getBF16Type();
    if (auto constantOp = value.getDefiningOp<arith::ConstantOp>()) {
      if (auto floatAttr = dyn_cast<FloatAttr>(constantOp.getValue())) {
        APFloat f32Value = floatAttr.getValue();
        bool losesInfo = false;
        APFloat bf16Value(f32Value);
        bf16Value.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &losesInfo);
        FloatAttr bf16Attr = FloatAttr::get(bf16Type, bf16Value);
        return builder.create<arith::ConstantOp>(loc, bf16Type, bf16Attr);
      }
    }
    if (auto extFOp = value.getDefiningOp<arith::ExtFOp>()) {
      if (extFOp.getIn().getType().isBF16()) {
        return extFOp.getIn();
      }
    }
    return builder.create<arith::TruncFOp>(loc, bf16Type, value);
  }
  return value;
}

// Pattern to convert (affine|memref).load from bf16 memref to f32
// Benefit = 3: Higher priority to process loads first (before arithmetic ops)
template <typename LoadOpTy, typename StoreOpTy>
struct LoadBF16ToF32Pattern : public OpRewritePattern<LoadOpTy> {
  explicit LoadBF16ToF32Pattern(MLIRContext *context, PatternBenefit benefit = 3)
      : OpRewritePattern<LoadOpTy>(context, benefit) {}

  LogicalResult matchAndRewrite(LoadOpTy loadOp, PatternRewriter &rewriter) const override {
    Value memref = loadOp.getMemRef();
    auto memrefType = dyn_cast<MemRefType>(memref.getType());
    if (!memrefType || !isa<BFloat16Type>(memrefType.getElementType())) {
      return failure();  // Not a bf16 memref, skip
    }

    Value loadedValue = loadOp.getResult();
    if (!llvm::any_of(loadedValue.getUses(), [](OpOperand &use) {
          return !isa<StoreOpTy, arith::ExtFOp, arith::BitcastOp>(use.getOwner());
        })) {
      return failure();  // All uses are store / BitcastOp / ExtFOp, skip conversion
    }

    Location loc = loadOp.getLoc();
    rewriter.setInsertionPointAfter(loadOp);
    Value f32Value = convertToF32(rewriter, loc, loadedValue);
    Operation *conversionOp = f32Value.getDefiningOp();

    rewriter.replaceUsesWithIf(loadedValue, f32Value,
                               [conversionOp](OpOperand &use) { return use.getOwner() != conversionOp; });
    return success();
  }
};

// Pattern to convert (affine|memref).load from i64 memref to i32
// Benefit = 3: Higher priority to process loads first (before arithmetic ops)
template <typename LoadOpTy, typename StoreOpTy>
struct LoadI64ToI32Pattern : public OpRewritePattern<LoadOpTy> {
  explicit LoadI64ToI32Pattern(MLIRContext *context, PatternBenefit benefit = 3)
      : OpRewritePattern<LoadOpTy>(context, benefit) {}

  LogicalResult matchAndRewrite(LoadOpTy loadOp, PatternRewriter &rewriter) const override {
    Value memref = loadOp.getMemRef();
    auto memrefType = dyn_cast<MemRefType>(memref.getType());
    if (!memrefType) {
      return failure();
    }
    auto elemTy = dyn_cast<IntegerType>(memrefType.getElementType());
    if (!elemTy || elemTy.getWidth() != kI64BitWidth) {
      return failure();
    }

    Value loadedValue = loadOp.getResult();
    if (!llvm::any_of(loadedValue.getUses(),
                      [](OpOperand &use) { return !isa<StoreOpTy, arith::TruncIOp>(use.getOwner()); })) {
      return failure();
    }

    Location loc = loadOp.getLoc();
    rewriter.setInsertionPointAfter(loadOp);
    Value i32Value = convertToI32(rewriter, loc, loadedValue);
    Operation *conversionOp = i32Value.getDefiningOp();
    rewriter.replaceUsesWithIf(loadedValue, i32Value,
                               [conversionOp](OpOperand &use) { return use.getOwner() != conversionOp; });
    return success();
  }
};

// Trait for store op recreation: affine needs affineMapAttr, memref doesn't.
template <typename StoreOpTy>
struct StoreRecreator;

template <>
struct StoreRecreator<affine::AffineStoreOp> {
  static void recreate(PatternRewriter &rewriter, affine::AffineStoreOp storeOp, Value value, Value memref) {
    rewriter.replaceOpWithNewOp<affine::AffineStoreOp>(storeOp, value, memref, storeOp.getAffineMapAttr().getValue(),
                                                       storeOp.getIndices());
  }
};

template <>
struct StoreRecreator<memref::StoreOp> {
  static void recreate(PatternRewriter &rewriter, memref::StoreOp storeOp, Value value, Value memref) {
    rewriter.replaceOpWithNewOp<memref::StoreOp>(storeOp, value, memref, storeOp.getIndices());
  }
};

// Pattern to convert (affine|memref).store wider float value to bf16 memref
// Benefit = 2: Medium priority, process stores after loads but before arithmetic ops
template <typename StoreOpTy>
struct StoreWideFPToBF16Pattern : public OpRewritePattern<StoreOpTy> {
  explicit StoreWideFPToBF16Pattern(MLIRContext *context, PatternBenefit benefit = 2)
      : OpRewritePattern<StoreOpTy>(context, benefit) {}
  LogicalResult matchAndRewrite(StoreOpTy storeOp, PatternRewriter &rewriter) const override {
    Value valueToStore = storeOp.getValueToStore();
    Value memref = storeOp.getMemRef();

    auto memrefType = dyn_cast<MemRefType>(memref.getType());
    if (!memrefType) {
      return failure();
    }

    if (!isa<BFloat16Type>(memrefType.getElementType()) || !isa<Float32Type, Float64Type>(valueToStore.getType())) {
      return failure();
    }

    Value bf16Value = convertWideFPToBF16(rewriter, storeOp.getLoc(), valueToStore);
    StoreRecreator<StoreOpTy>::recreate(rewriter, storeOp, bf16Value, memref);
    return success();
  }
};

// Pattern to convert (affine|memref).store i32 value to i64 memref
// Benefit = 2: Medium priority, process stores after loads but before arithmetic ops
template <typename StoreOpTy>
struct StoreI64ToI32Pattern : public OpRewritePattern<StoreOpTy> {
  explicit StoreI64ToI32Pattern(MLIRContext *context, PatternBenefit benefit = 2)
      : OpRewritePattern<StoreOpTy>(context, benefit) {}
  LogicalResult matchAndRewrite(StoreOpTy storeOp, PatternRewriter &rewriter) const override {
    Value valueToStore = storeOp.getValueToStore();
    Value memref = storeOp.getMemRef();

    auto memrefType = dyn_cast<MemRefType>(memref.getType());
    if (!memrefType) {
      return failure();
    }

    auto elemTy = dyn_cast<IntegerType>(memrefType.getElementType());
    if (!elemTy || elemTy.getWidth() != kI64BitWidth) {
      return failure();
    }

    auto valTy = dyn_cast<IntegerType>(valueToStore.getType());
    if (!valTy || valTy.getWidth() != kI32BitWidth) {
      return failure();
    }

    bool isUnsigned = (valTy.getSignedness() == IntegerType::Unsigned);
    Value i64Value = isUnsigned ? rewriter.create<arith::ExtUIOp>(storeOp.getLoc(), elemTy, valueToStore).getResult()
                                : rewriter.create<arith::ExtSIOp>(storeOp.getLoc(), elemTy, valueToStore);
    StoreRecreator<StoreOpTy>::recreate(rewriter, storeOp, i64Value, memref);
    return success();
  }
};

// Pattern to convert affine.load from bf16 memref to f32
// Benefit = 3: Higher priority to process loads first (before arithmetic ops)
// Pattern to convert affine.load from i64 memref to i32
struct TruncFOpPattern : public OpRewritePattern<arith::TruncFOp> {
  explicit TruncFOpPattern(MLIRContext *context, PatternBenefit benefit = 2)
      : OpRewritePattern<arith::TruncFOp>(context, benefit) {}
  LogicalResult matchAndRewrite(arith::TruncFOp truncOp, PatternRewriter &rewriter) const override {
    Value value = truncOp.getIn();
    if (value.getType() == truncOp.getResult().getType()) {
      rewriter.replaceOp(truncOp, value);
      return success();
    }
    if (isa<BFloat16Type>(truncOp.getResult().getType()) && isa<arith::ConstantOp>(value.getDefiningOp())) {
      Value bf16Value = convertWideFPToBF16(rewriter, truncOp.getLoc(), value);
      rewriter.replaceOp(truncOp, bf16Value);
      return success();
    }
    if (isa<Float32Type>(truncOp.getResult().getType()) && isa<arith::ConstantOp>(value.getDefiningOp())) {
      Value f32Value = convertToF32(rewriter, truncOp.getLoc(), value);
      rewriter.replaceOp(truncOp, f32Value);
      return success();
    }
    return failure();
  }
};

// `extui(trunci(x))` keeps the low bits of `x`, so fold it into a wide-domain
// mask: the narrowing hop would otherwise saturate and destroy the low bits.
struct ExtUIOfTruncIOpPattern : public OpRewritePattern<arith::ExtUIOp> {
  explicit ExtUIOfTruncIOpPattern(MLIRContext *context, PatternBenefit benefit = 5)
      : OpRewritePattern<arith::ExtUIOp>(context, benefit) {}

  LogicalResult matchAndRewrite(arith::ExtUIOp extOp, PatternRewriter &rewriter) const override {
    Value narrow = extOp.getIn();
    auto narrowTy = dyn_cast<IntegerType>(narrow.getType());
    auto resultTy = dyn_cast<IntegerType>(extOp.getResult().getType());
    auto truncOp = narrow.getDefiningOp<arith::TruncIOp>();
    // Uses are rewritten independently, so a shared narrowing value keeps its
    // remaining users intact.
    if (!truncOp || !narrowTy || !resultTy) {
      return failure();
    }
    auto wideTy = dyn_cast<IntegerType>(truncOp.getIn().getType());
    if (!wideTy || wideTy.getWidth() <= narrowTy.getWidth() ||
        resultTy.getWidth() < wideTy.getWidth()) {
      return failure();
    }
    // The masked value fits the result width, so no narrowing hop remains.
    APInt mask = APInt::getLowBitsSet(wideTy.getWidth(), narrowTy.getWidth());
    Value maskValue = rewriter.create<arith::ConstantOp>(
        extOp.getLoc(), rewriter.getIntegerAttr(wideTy, mask));
    Value masked = rewriter.create<arith::AndIOp>(extOp.getLoc(), truncOp.getIn(), maskValue);
    if (resultTy.getWidth() == wideTy.getWidth()) {
      rewriter.replaceOp(extOp, masked);
    } else {
      rewriter.replaceOpWithNewOp<arith::ExtUIOp>(extOp, resultTy, masked);
    }
    return success();
  }
};



// Boolean and/or cannot stay in the i1 domain: the PyPTO backend has no BOOL
// bitwise tile op, and a BOOL lane cannot share a carrier with the integer
// lanes that broadcast padding produces. Widen the operands to INT8 0/1 lanes;
// the consuming select rebuilds its predicate with `cmpi ne 0`. One operand is
// extended with extui and the other with extsi on purpose: the canonicalizer
// folds `and(extui, extui)` and `and(extsi, extsi)` back into an i1 and, but
// has no rule for the mixed form.
template <typename LogicalOp>
struct BoolBitwiseToLanesPattern : public OpRewritePattern<LogicalOp> {
  explicit BoolBitwiseToLanesPattern(MLIRContext *context, PatternBenefit benefit = 4)
      : OpRewritePattern<LogicalOp>(context, benefit) {}

  LogicalResult matchAndRewrite(LogicalOp op, PatternRewriter &rewriter) const override {
    auto resultTy = dyn_cast<IntegerType>(op.getResult().getType());
    if (!resultTy || resultTy.getWidth() != kBoolBitWidth) {
      return failure();
    }
    Location loc = op.getLoc();
    Type lanesTy = rewriter.getI8Type();
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    if (lhs.getType().isInteger(kBoolBitWidth)) {
      lhs = rewriter.create<arith::ExtUIOp>(loc, lanesTy, lhs);
    }
    if (rhs.getType().isInteger(kBoolBitWidth)) {
      rhs = rewriter.create<arith::ExtSIOp>(loc, lanesTy, rhs);
    }
    rewriter.replaceOpWithNewOp<LogicalOp>(op, lanesTy, lhs, rhs);
    return success();
  }
};

// A select condition that is not i1 carries 0/1 value lanes. Rebuild the i1
// predicate so the mask stays usable once the lanes are widened.
struct SelectPredicatePattern : public OpRewritePattern<arith::SelectOp> {
  explicit SelectPredicatePattern(MLIRContext *context, PatternBenefit benefit = 6)
      : OpRewritePattern<arith::SelectOp>(context, benefit) {}

  LogicalResult matchAndRewrite(arith::SelectOp op, PatternRewriter &rewriter) const override {
    Value condition = op.getCondition();
    auto conditionTy = dyn_cast<IntegerType>(condition.getType());
    if (!conditionTy || conditionTy.getWidth() == kBoolBitWidth) {
      return failure();
    }
    Location loc = op.getLoc();
    Value zero = rewriter.create<arith::ConstantOp>(loc, rewriter.getIntegerAttr(conditionTy, 0));
    Value predicate = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, condition, zero);
    op->setOperand(0, predicate);
    return success();
  }
};

struct TruncIOpPattern : public OpRewritePattern<arith::TruncIOp> {
  explicit TruncIOpPattern(MLIRContext *context, bool bridgeI32ToI8 = true, PatternBenefit benefit = 2)
      : OpRewritePattern<arith::TruncIOp>(context, benefit), bridgeI32ToI8(bridgeI32ToI8) {}

  bool bridgeI32ToI8;
  LogicalResult matchAndRewrite(arith::TruncIOp truncOp, PatternRewriter &rewriter) const override {
    Value value = truncOp.getIn();
    if (truncOp->use_empty()) {
      rewriter.eraseOp(truncOp);
      return success();
    }
    if (value.getType() == truncOp.getResult().getType()) {
      rewriter.replaceOp(truncOp, value);
      return success();
    }
    // Fold trunci of a constant
    if (auto constantOp = value.getDefiningOp<arith::ConstantOp>()) {
      auto resIntTy = dyn_cast<IntegerType>(truncOp.getResult().getType());
      if (!resIntTy) {
        return failure();
      }
      IntegerAttr intAttr = dyn_cast<IntegerAttr>(constantOp.getValue());
      if (!intAttr) {
        return failure();
      }
      APInt truncated = intAttr.getValue().trunc(resIntTy.getWidth());
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(truncOp, resIntTy, rewriter.getIntegerAttr(resIntTy, truncated));
      return success();
    }
    // Bare i32 -> i8 truncation: mask to [0, 255] (exact through the FP16
    // bridge), then narrow non-saturating — CastToPyptoPattern pins
    // saturation_mode="off" for 8-bit fptosi/fptoui — which is the identity
    // on that range and keeps the x & 0xFF bit pattern.
    // Reg-based targets convert i32 -> i8 natively; keep trunci as is.
    if (!bridgeI32ToI8) {
      return failure();
    }
    auto srcIntTy = dyn_cast<IntegerType>(value.getType());
    auto resIntTy = dyn_cast<IntegerType>(truncOp.getResult().getType());
    if (!srcIntTy || !resIntTy || srcIntTy.getWidth() != kI32BitWidth ||
        resIntTy.getWidth() != kI8BitWidth) {
      return failure();
    }
    // Let ExtUIOfTruncIOpPattern fold extui pairs first; other users
    // (including compares) consume the exact materialized i8.
    if (llvm::any_of(truncOp->getUsers(), [](Operation *user) {
          return isa<arith::ExtUIOp>(user);
        })) {
      return failure();
    }
    Location loc = truncOp.getLoc();
    Value mask = rewriter.create<arith::ConstantIntOp>(loc, 0xFF, kI32BitWidth);
    Value low = rewriter.create<arith::AndIOp>(loc, value, mask);
    Value half = rewriter.create<arith::SIToFPOp>(loc, rewriter.getF16Type(), low);
    rewriter.replaceOpWithNewOp<arith::FPToSIOp>(truncOp, resIntTy, half);
    return success();
  }
};

struct ExtFOpPattern : public OpRewritePattern<arith::ExtFOp> {
  explicit ExtFOpPattern(MLIRContext *context, PatternBenefit benefit = 2)
      : OpRewritePattern<arith::ExtFOp>(context, benefit) {}
  LogicalResult matchAndRewrite(arith::ExtFOp extFOp, PatternRewriter &rewriter) const override {
    Value value = extFOp.getIn();
    if (value.getType() == extFOp.getResult().getType()) {
      rewriter.replaceOp(extFOp, value);
      return success();
    }
    return failure();
  }
};

// The Ascend backend does not support scalar i8-to-f32 conversion directly.
// Route both signed and unsigned conversions through f16, which exactly
// represents every i8 value and is supported by the backend conversion path.
template <typename IntToFPOp>
struct I8ToF32Pattern final : public OpRewritePattern<IntToFPOp> {
  explicit I8ToF32Pattern(MLIRContext *context, PatternBenefit benefit = 4)
      : OpRewritePattern<IntToFPOp>(context, benefit) {}

  LogicalResult matchAndRewrite(IntToFPOp op, PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<IntegerType>(op.getIn().getType());
    auto resultType = dyn_cast<Float32Type>(op.getResult().getType());
    if (!inputType || inputType.getWidth() != kI8BitWidth || !resultType) {
      return failure();
    }

    Location loc = op.getLoc();
    Value f16 = rewriter.create<IntToFPOp>(loc, rewriter.getF16Type(), op.getIn());
    Value f32 = rewriter.create<arith::ExtFOp>(loc, rewriter.getF32Type(), f16);
    rewriter.replaceOp(op, f32);
    return success();
  }
};

// Share the FP16 bridge for i8 -> i64 and non-reg-based i1/i8 -> i32.
template <typename ExtOp>
struct ExtIOpPattern : public OpRewritePattern<ExtOp> {
  bool bridgeToI32;

  explicit ExtIOpPattern(MLIRContext *context, bool bridgeToI32)
      : OpRewritePattern<ExtOp>(context, 3), bridgeToI32(bridgeToI32) {}

  /// Reg-based targets widen integers natively, but by the signedness of the
  /// tile the source maps to: a bare zero extension of a byte or a half would
  /// come out sign-extended. Such an extension widens signed and keeps the
  /// source bits with the same wide-domain mask the FP16 bridge uses below.
  static bool zeroExtendsNarrowSource(bool bridgeToI32, bool isSigned, Type inTy, Type outTy) {
    auto srcIntTy = dyn_cast<IntegerType>(inTy);
    return !bridgeToI32 && !isSigned && srcIntTy && outTy.isInteger(kI32BitWidth) &&
           srcIntTy.getWidth() > kBoolBitWidth && srcIntTy.getWidth() < kI32BitWidth;
  }

  LogicalResult matchAndRewrite(ExtOp op, PatternRewriter &rewriter) const override {
    Value in = op.getIn();
    Type inTy = in.getType();
    Type outTy = op.getResult().getType();
    bool isBool = inTy.isInteger(kBoolBitWidth);
    bool isSigned = isa<arith::ExtSIOp>(op.getOperation());
    if (zeroExtendsNarrowSource(bridgeToI32, isSigned, inTy, outTy)) {
      Location loc = op.getLoc();
      Value wide = rewriter.create<arith::ExtSIOp>(loc, outTy, in);
      Value mask =
        rewriter.create<arith::ConstantIntOp>(loc, (1 << cast<IntegerType>(inTy).getWidth()) - 1, kI32BitWidth);
      rewriter.replaceOpWithNewOp<arith::AndIOp>(op, wide, mask);
      return success();
    }
    bool toI32 = bridgeToI32 && (isBool || inTy.isInteger(kI8BitWidth)) && outTy.isInteger(kI32BitWidth);
    bool toI64 = isSigned && inTy.isInteger(kI8BitWidth) && outTy.isInteger(kI64BitWidth);
    if (!toI32 && !toI64) {
      return failure();
    }
    Location loc = op.getLoc();
    // Bool storage becomes i8 later: preserve 0/1 before applying signed extension.
    Value half = isBool ? rewriter.create<arith::UIToFPOp>(loc, rewriter.getF16Type(), in).getResult()
                        : rewriter.create<arith::SIToFPOp>(loc, rewriter.getF16Type(), in).getResult();
    Value wide = rewriter.create<arith::FPToSIOp>(loc, rewriter.getI32Type(), half);
    if (isBool && isSigned) {
      Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, kI32BitWidth);
      wide = rewriter.create<arith::SubIOp>(loc, zero, wide);
    } else if (!isBool && !isSigned) {
      // PyPTO maps signless i8 to INT8; retain unsigned values 128..255.
      Value mask = rewriter.create<arith::ConstantIntOp>(loc, 255, kI32BitWidth);
      wide = rewriter.create<arith::AndIOp>(loc, wide, mask);
    }
    if (toI64) {
      wide = rewriter.create<arith::ExtSIOp>(loc, outTy, wide);
    }
    rewriter.replaceOp(op, wide);
    return success();
  }
};

struct BitcastOpPattern : public OpRewritePattern<arith::BitcastOp> {
  explicit BitcastOpPattern(MLIRContext *context, PatternBenefit benefit = 2)
      : OpRewritePattern<arith::BitcastOp>(context, benefit) {}
  LogicalResult matchAndRewrite(arith::BitcastOp bitcastOp, PatternRewriter &rewriter) const override {
    Value value = bitcastOp.getIn();
    if (value.getType() == bitcastOp.getResult().getType()) {
      rewriter.replaceOp(bitcastOp, value);
      return success();
    }
    auto resType = bitcastOp.getResult().getType();
    if (isa<Float32Type>(value.getType()) && resType.getIntOrFloatBitWidth() == kI16BitWidth) {
      Value bf16Value = convertWideFPToBF16(rewriter, bitcastOp.getLoc(), value);
      rewriter.replaceOpWithNewOp<arith::BitcastOp>(bitcastOp, resType, bf16Value);
    }
    return failure();
  }
};

// Pattern to convert affine.for wider float value to bf16 memref
struct AffineForFPToBF16Pattern : public OpRewritePattern<affine::AffineForOp> {
  explicit AffineForFPToBF16Pattern(MLIRContext *context, PatternBenefit benefit = 3)
      : OpRewritePattern<affine::AffineForOp>(context, benefit) {}
  LogicalResult matchAndRewrite(affine::AffineForOp forOp, PatternRewriter &rewriter) const override {
    auto inits = forOp.getInitsMutable();
    if (inits.empty()) {
      return failure();
    }
    auto args = forOp.getRegionIterArgs();
    auto results = forOp.getResults();
    bool isMatch = false;
    for (size_t i = 0; i < inits.size(); i++) {
      Type valueType = inits[i].get().getType();
      if (isa<BFloat16Type, Float64Type>(valueType)) {
        isMatch = true;
        auto value = convertToF32(rewriter, forOp.getLoc(), inits[i].get());
        args[i].setType(value.getType());
        results[i].setType(value.getType());
        inits[i].set(value);
      }
    }
    if (!isMatch) {
      return failure();
    }
    return success();
  }
};

// Pattern to convert affine.for i64 induction init values to i32
struct AffineForI64ToI32Pattern : public OpRewritePattern<affine::AffineForOp> {
  explicit AffineForI64ToI32Pattern(MLIRContext *context, PatternBenefit benefit = 3)
      : OpRewritePattern<affine::AffineForOp>(context, benefit) {}
  LogicalResult matchAndRewrite(affine::AffineForOp forOp, PatternRewriter &rewriter) const override {
    auto inits = forOp.getInitsMutable();
    if (inits.empty()) {
      return failure();
    }
    auto args = forOp.getRegionIterArgs();
    auto results = forOp.getResults();
    bool isMatch = false;
    for (size_t i = 0; i < inits.size(); i++) {
      Type valueType = inits[i].get().getType();
      auto intTy = dyn_cast<IntegerType>(valueType);
      if (intTy && intTy.getWidth() == kI64BitWidth) {
        isMatch = true;
        auto value = convertToI32(rewriter, forOp.getLoc(), inits[i].get());
        args[i].setType(value.getType());
        results[i].setType(value.getType());
        inits[i].set(value);
      }
    }
    if (!isMatch) {
      return failure();
    }
    return success();
  }
};

FailureOr<Operation *> legalizeOp(Operation *op, ValueRange operands, const TypeConverter &converter,
                                  PatternRewriter &rewriter, bool enableI64ToI32) {
  assert(op && "Invalid op");
  Location loc = op->getLoc();

  bool isMatch = false;
  SmallVector<Value, kSmallVectorSizeFour> newOperands;
  for (auto operand : operands) {
    Type operandType = operand.getType();
    if (isa<BFloat16Type, Float64Type>(operandType)) {
      isMatch = true;
      Value f32Value = convertToF32(rewriter, loc, operand);
      newOperands.push_back(f32Value);
    } else if (enableI64ToI32) {
      auto intTy = dyn_cast<IntegerType>(operandType);
      if (intTy && intTy.getWidth() == kI64BitWidth) {
        isMatch = true;
        Value i32Value = convertToI32(rewriter, loc, operand);
        newOperands.push_back(i32Value);
        continue;
      }
      newOperands.push_back(operand);
    } else {
      newOperands.push_back(operand);
    }
  }
  if (!isMatch && converter.isLegal(op->getResultTypes())) {
    return rewriter.notifyMatchFailure(loc, "op already legal");
  }
  OperationState newOp(loc, op->getName());
  newOp.addOperands(newOperands);

  SmallVector<Type> newResultTypes;
  if (failed(converter.convertTypes(op->getResultTypes(), newResultTypes))) {
    return rewriter.notifyMatchFailure(loc, "couldn't convert return types");
  }

  newOp.addTypes(newResultTypes);
  newOp.addAttributes(op->getAttrs());
  return rewriter.create(newOp);
}

struct AffineIfAlignResultTypesWithYieldPattern : public OpRewritePattern<affine::AffineIfOp> {
  explicit AffineIfAlignResultTypesWithYieldPattern(MLIRContext *context, PatternBenefit benefit = 0)
      : OpRewritePattern<affine::AffineIfOp>(context, benefit) {}

  LogicalResult matchAndRewrite(affine::AffineIfOp ifOp, PatternRewriter &rewriter) const override {
    (void)rewriter;
    if (ifOp.getNumResults() == 0) {
      return failure();
    }
    auto thenYield = dyn_cast<affine::AffineYieldOp>(ifOp.getThenRegion().front().getTerminator());
    if (!thenYield) {
      return failure();
    }
    SmallVector<Type> yieldTypes(thenYield.getOperandTypes());
    if (yieldTypes.size() != ifOp.getNumResults()) {
      return failure();
    }
    if (!ifOp.getElseRegion().empty()) {
      auto elseYield = dyn_cast<affine::AffineYieldOp>(ifOp.getElseRegion().front().getTerminator());
      if (!elseYield) {
        return failure();
      }
      SmallVector<Type> elseTypes(elseYield.getOperandTypes());
      if (elseTypes != yieldTypes) {
        return failure();
      }
    }

    bool mismatch = false;
    for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
      if (ifOp.getResult(i).getType() != yieldTypes[i]) {
        mismatch = true;
        break;
      }
    }
    if (!mismatch) {
      return failure();
    }

    for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
      ifOp.getResult(i).setType(yieldTypes[i]);
    }
    return success();
  }
};

struct LegalizeBF16RewritePattern final : RewritePattern {
  explicit LegalizeBF16RewritePattern(MLIRContext *context, const TypeConverter &converter, bool enableI64ToI32,
                                      PatternBenefit benefit = 1)
      : RewritePattern(MatchAnyOpTypeTag{}, benefit, context),
        typeConverter(converter),
        enableI64ToI32(enableI64ToI32) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (isa<affine::AffineLoadOp, affine::AffineStoreOp, arith::ExtFOp, arith::TruncFOp, arith::ConstantOp,
            arith::BitcastOp, arith::ExtSIOp, arith::TruncIOp, arith::ExtUIOp, arith::IndexCastOp, arith::IndexCastUIOp,
            memref::LoadOp, memref::StoreOp>(op)) {
      return failure();
    }
    if (op->getNumRegions() != 0) {
      return failure();
    }
    FailureOr<Operation *> legalized = legalizeOp(op, op->getOperands(), typeConverter, rewriter, enableI64ToI32);
    if (failed(legalized)) {
      return failure();
    }

    rewriter.replaceOp(op, (*legalized));
    return success();
  }

 private:
  TypeConverter typeConverter;
  bool enableI64ToI32;
};

class LegalizeIntegerComparePattern : public OpRewritePattern<arith::CmpIOp> {
 public:
  explicit LegalizeIntegerComparePattern(MLIRContext *context, PatternBenefit benefit = 1)
      : OpRewritePattern<arith::CmpIOp>(context, benefit) {}

  LogicalResult matchAndRewrite(arith::CmpIOp op, PatternRewriter &rewriter) const override {
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    auto type = dyn_cast<IntegerType>(lhs.getType());
    if (!type || type.getWidth() > 32) {
      return failure();
    }

    Location loc = op.getLoc();
    Pred pred = op.getPredicate();
    bool unsignedOrder = isUnsignedOrder(pred);
    if (type.getWidth() < 32) {
      lhs = widenCompareValue(lhs, type, unsignedOrder, rewriter, loc);
      rhs = widenCompareValue(rhs, type, unsignedOrder, rewriter, loc);
    } else if (pred == Pred::eq || pred == Pred::ne) {
      return failure();
    } else if (unsignedOrder) {
      // Flipping the sign bit maps unsigned order to signed order.
      Value bias = rewriter.create<arith::ConstantIntOp>(loc, INT32_MIN, 32);
      lhs = rewriter.createOrFold<arith::XOrIOp>(loc, lhs, bias);
      rhs = rewriter.createOrFold<arith::XOrIOp>(loc, rhs, bias);
    }
    if (pred != Pred::eq && pred != Pred::ne) {
      Value maximum = rewriter.create<arith::MaxSIOp>(loc, lhs, rhs);
      // max(a,b) == a implements >=; max(a,b) != a implements <.
      Value selected = compareRhs(pred) ? rhs : lhs;
      lhs = maximum;
      rhs = selected;
      pred = isStrictOrder(pred) ? Pred::ne : Pred::eq;
    }

    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, pred, lhs, rhs);
    return success();
  }

 private:
  using Pred = arith::CmpIPredicate;

  static bool isUnsignedOrder(Pred pred) {
    return pred == Pred::ult || pred == Pred::ule || pred == Pred::ugt || pred == Pred::uge;
  }

  static bool isStrictOrder(Pred pred) {
    return pred == Pred::slt || pred == Pred::ult || pred == Pred::sgt || pred == Pred::ugt;
  }

  static bool compareRhs(Pred pred) {
    return pred == Pred::sgt || pred == Pred::ugt || pred == Pred::sle || pred == Pred::ule;
  }

  static Value widenCompareValue(Value value, IntegerType type, bool unsignedOrder, OpBuilder &builder, Location loc) {
    if (type.getWidth() == 8) {
      // The conversion through f16 preserves every i8 value exactly.
      Value fp = builder.createOrFold<arith::SIToFPOp>(loc, builder.getF16Type(), value);
      Value extended = builder.createOrFold<arith::FPToSIOp>(loc, builder.getI32Type(), fp);
      if (!unsignedOrder) {
        return extended;
      }
      Value mask = builder.create<arith::ConstantIntOp>(loc, 255, 32);
      return builder.createOrFold<arith::AndIOp>(loc, extended, mask);
    }
    if (unsignedOrder) {
      return builder.createOrFold<arith::ExtUIOp>(loc, builder.getI32Type(), value);
    }
    return builder.createOrFold<arith::ExtSIOp>(loc, builder.getI32Type(), value);
  }
};

class LegalizeTypeForAscend : public impl::LegalizeTypeForAscendBase<LegalizeTypeForAscend> {
 public:
  explicit LegalizeTypeForAscend(bool enableI64ToI32_ = false, const std::string &arch_ = "") {
    enableI64ToI32 = enableI64ToI32_;
    arch = arch_;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *context = &getContext();

    RewritePatternSet patterns(context);

    TypeConverter typeConverter;
    typeConverter.addConversion([](Type type) -> std::optional<Type> { return type; });
    typeConverter.addConversion([](FloatType type) -> std::optional<Type> {
      if (isa<BFloat16Type, Float64Type>(type)) {
        return Float32Type::get(type.getContext());
      }
      return std::nullopt;
    });
    if (enableI64ToI32) {
      typeConverter.addConversion([](IntegerType type) -> std::optional<Type> {
        if (type.getWidth() == kI64BitWidth) {
          return IntegerType::get(type.getContext(), kI32BitWidth);
        }
        return std::nullopt;
      });
    }

    // Add patterns for affine operations
    patterns.add<LoadBF16ToF32Pattern<affine::AffineLoadOp, affine::AffineStoreOp>>(context);
    patterns.add<StoreWideFPToBF16Pattern<affine::AffineStoreOp>>(context);
    patterns.add<AffineForFPToBF16Pattern>(context);
    patterns.add<LoadBF16ToF32Pattern<memref::LoadOp, memref::StoreOp>>(context);
    patterns.add<StoreWideFPToBF16Pattern<memref::StoreOp>>(context);
    patterns.add<ExtFOpPattern>(context);
    patterns.add<I8ToF32Pattern<arith::SIToFPOp>, I8ToF32Pattern<arith::UIToFPOp>>(context);
    const auto *hardwareConfig = akg::findHardwareConfig(arch);
    const bool regBasedArch = hardwareConfig && hardwareConfig->isRegBasedArch;
    patterns.add<ExtIOpPattern<arith::ExtSIOp>, ExtIOpPattern<arith::ExtUIOp>>(context, !regBasedArch);
    // The extui(trunci) fold is plain integer arithmetic, so it applies to every
    // target: both casts of a uint8 round trip disappear.
    patterns.add<ExtUIOfTruncIOpPattern>(context);
    // The FP16-bridge narrowing and the compare widening only apply to
    // non-reg-based targets; reg-based targets convert i32 <-> i8 natively.
    if (!regBasedArch) {
      patterns.add<LegalizeIntegerComparePattern>(context);
    }
    // Boolean masks are widened to INT8 lanes before vectorization so the
    // PyPTO tile ops never see BOOL bitwise lanes.
    patterns.add<BoolBitwiseToLanesPattern<arith::AndIOp>, BoolBitwiseToLanesPattern<arith::OrIOp>>(context);
    patterns.add<SelectPredicatePattern>(context);
    // TruncIOpPattern also legalizes bare i32 -> i8 truncation away from the
    // saturating narrowing cast, so it must run in every mode, not only I64.
    patterns.add<TruncIOpPattern>(context, !regBasedArch);
    patterns.add<TruncFOpPattern>(context);
    patterns.add<BitcastOpPattern>(context);
    patterns.add<LegalizeBF16RewritePattern>(context, typeConverter, enableI64ToI32);
    patterns.add<AffineIfAlignResultTypesWithYieldPattern>(context);
    if (enableI64ToI32) {
      patterns.add<LoadI64ToI32Pattern<affine::AffineLoadOp, affine::AffineStoreOp>>(context);
      patterns.add<StoreI64ToI32Pattern<affine::AffineStoreOp>>(context);
      patterns.add<AffineForI64ToI32Pattern>(context);
      patterns.add<LoadI64ToI32Pattern<memref::LoadOp, memref::StoreOp>>(context);
      patterns.add<StoreI64ToI32Pattern<memref::StoreOp>>(context);
    }

    GreedyRewriteConfig config;
    config.useTopDownTraversal = true;

    // Apply patterns using greedy pattern rewrite driver
    if (failed(applyPatternsAndFoldGreedily(func, std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

}  // namespace
std::unique_ptr<OperationPass<func::FuncOp>> createLegalizeTypeForAscendPass(bool enableI64ToI32,
                                                                             const std::string &arch) {
  return std::make_unique<LegalizeTypeForAscend>(enableI64ToI32, arch);
}
}  // namespace mlir
