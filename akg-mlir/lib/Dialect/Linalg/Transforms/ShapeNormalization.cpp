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

#include "akg/Dialect/Linalg/Transforms/ShapeNormalization.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <memory>
#include <type_traits>
#include <variant>

#include "akg/Analysis/SymbolicShapeAnalysis.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "akg/Utils/Constants.h"

namespace mlir {
#define GEN_PASS_DECL_SHAPENORMALIZATION
#define GEN_PASS_DEF_SHAPENORMALIZATION
#include "akg/Dialect/Linalg/Passes.h.inc"

}  // namespace mlir

namespace mlir {
using linalg::GenericOp;

namespace {
constexpr size_t kMaxAxisRenameHops = 256;
struct GlobalTargetInfo {
  SmallVector<std::string> symShape;
  SmallVector<int64_t> shape;
};

struct ShapeNormalState;

struct OpAdapter {
  virtual ~OpAdapter() = default;
  virtual bool match(Operation *op) const = 0;
  virtual void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const = 0;
  virtual void assignLabels(Operation *op, ShapeNormalState &state) const = 0;
  virtual void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const = 0;
};

struct OpAdapterRegistry {
  SmallVector<std::unique_ptr<OpAdapter>> adapters;
  void registerAdapter(std::unique_ptr<OpAdapter> adapter) { adapters.push_back(std::move(adapter)); }
  const OpAdapter *get(Operation *op) const {
    if (op == nullptr) {
      return nullptr;
    }
    for (auto &ptr : adapters) {
      if (ptr && ptr->match(op)) {
        return ptr.get();
      }
    }
    return nullptr;
  }
};

static const OpAdapterRegistry &getOpAdapterRegistry();

using ShapeDimValue = std::variant<Value, std::string, int64_t>;

struct ShapeNormalState {
  SymbolicShapeAnalysis &manager;
  bool isSupported = true;
  llvm::StringMap<int64_t> axisSizes;
  llvm::StringMap<std::pair<Value, int64_t>> dynSymtoArgDim;
  llvm::StringMap<Value> dynSymToDimValue;
  DenseMap<Value, DenseMap<int64_t, Value>> shapeStoreMap;
  DenseSet<Value> ValuesinFunc;
  DenseMap<Operation *, DenseMap<Value, DenseMap<int64_t, std::string>>> preservedOneValueIndices;
  DenseMap<Operation *, SmallVector<SmallVector<std::string>>> returnOpShapes;
  DenseMap<Operation *, SmallVector<std::string>> affineMapSymDims;
  DenseMap<Operation *, SmallVector<std::string>> unbreakableAxis;
  DenseMap<Operation *, SmallVector<int64_t>> updatedAxesIndex;
  DenseMap<Value, Value> ssaMap;
  DenseSet<Operation *> entryMaterializedOps;
  DenseSet<Operation *> toDeleteOps;
  llvm::StringMap<SmallVector<std::string>> decompositions;
  llvm::StringMap<std::string> axisRenameMap;
  llvm::StringMap<GlobalTargetInfo> globalTargets;

  struct SubviewAxisTargetExpandRecord {
    int64_t axisIndex = -1;
    enum class Kind { SrcNeedsExpandOnly, ResultNeedsExpandOnly } kind;
    SmallVector<std::string> inputFinalAxes;
    SmallVector<std::string> outputFinalAxes;
    SmallVector<int64_t> FinalOffsets;
    SmallVector<int64_t> FinalSizes;
    SmallVector<int64_t> FinalStrides;
  };
  DenseMap<Operation *, SmallVector<SubviewAxisTargetExpandRecord, kSmallVectorSizeZero>> subviewPreExpandPlans;
  DenseMap<Operation *, SmallVector<std::string>> subviewOldSrcSymShape;

  ShapeNormalState() : manager(SymbolicShapeAnalysis::getInstance()) { axisSizes["1"] = 1; }

  void recordAxisRename(const std::string &oldAxis, const std::string &newAxis) {
    if (oldAxis == newAxis || oldAxis == "1") {
      return;
    }
    for (auto &kv : axisRenameMap) {
      if (kv.second == oldAxis) {
        kv.second = newAxis;
      }
    }
    axisRenameMap[oldAxis] = newAxis;
  }

  void applyRecordedAxisRenames(SmallVector<std::string> &axes) {
    for (std::string &ax : axes) {
      if (ax.empty() || ax == "1") {
        continue;
      }
      for (size_t hops = 0; hops < kMaxAxisRenameHops; ++hops) {
        auto it = axisRenameMap.find(ax);
        if (it == axisRenameMap.end()) {
          break;
        }
        if (it->second == ax) {
          break;
        }
        ax = it->second;
      }
    }
  }

  [[nodiscard]] SmallVector<std::string> getDecomposition(const std::string &axis) const {
    auto it = decompositions.find(axis);
    if (it != decompositions.end()) {
      return it->second;
    }
    return {};
  }

  SmallVector<int64_t> getAxesSizes(const SmallVector<std::string> &axes) {
    SmallVector<int64_t> sizes;
    std::transform(axes.begin(), axes.end(), std::back_inserter(sizes),
                   [this](const std::string &axis) { return axisSizes[axis]; });
    return sizes;
  }

  Value getOrCreateDynDimValue(const std::string &sym, PatternRewriter &rewriter, Location loc) {
    if (auto it = dynSymToDimValue.find(sym); it != dynSymToDimValue.end()) {
      return it->second;
    }
    auto dynIt = dynSymtoArgDim.find(sym);
    if (dynIt == dynSymtoArgDim.end()) {
      return nullptr;
    }
    auto [arg, idx] = dynIt->second;
    if (Value mapped = ssaMap.lookup(arg)) {
      arg = mapped;
    }
    Value dimVal;
    if (idx == -1) {
      if (arg.getType() != rewriter.getIndexType()) {
        dimVal = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), arg);
      } else {
        dimVal = arg;
      }
    } else {
      dimVal = rewriter.create<memref::DimOp>(loc, arg, idx);
    }
    dynSymToDimValue[sym] = dimVal;
    return dimVal;
  }

  SmallVector<std::string> expandGroupedAxes(const SmallVector<std::string> &groupedAxes) {
    SmallVector<std::string> result;
    for (const std::string &axis : groupedAxes) {
      SmallVector<std::string> expandedAxes = expandAxisRecursively(axis);
      result.append(expandedAxes);
    }

    SmallVector<std::string> newResult;
    std::copy_if(result.begin(), result.end(), std::back_inserter(newResult),
                 [](const std::string &axis) { return axis != "1"; });
    return newResult;
  }

  SmallVector<std::string> expandAxisRecursively(const std::string &axis) {
    auto decomposition = getDecomposition(axis);
    if (decomposition.empty()) {
      return {axis};
    }

    SmallVector<std::string> result;
    for (const std::string &childAxis : decomposition) {
      SmallVector<std::string> childExpansion = expandAxisRecursively(childAxis);
      result.append(childExpansion);
    }
    return result;
  }

  struct FinestDecompositionResult {
    bool success = true;
    SmallVector<std::string> finestAxes;
  };

  struct FinestSlices {
    SmallVector<SmallVector<std::string>> groupedAxes1;
    SmallVector<SmallVector<std::string>> groupedAxes2;
  };

  struct AxisSideInfo {
    const SmallVector<std::string> &axes;
    const SmallVector<int64_t> &sizes;
  };

  struct AxisCursor {
    std::string axis;
    int64_t size;
    int64_t idx;
  };

  FinestSlices unifyAxesGroupsToSlices(const SmallVector<std::string> &axesgroup1,
                                       const SmallVector<std::string> &axesgroup2) {
    FinestSlices result;
    SmallVector<int64_t> sizes1 = getAxesSizes(axesgroup1);
    SmallVector<int64_t> sizes2 = getAxesSizes(axesgroup2);

    SmallVector<SmallVector<std::string>> groupedAxes1;
    SmallVector<SmallVector<std::string>> groupedAxes2;

    SmallVector<std::string> tempAxes1;
    SmallVector<int64_t> tempSizes1;
    SmallVector<std::string> tempAxes2;
    SmallVector<int64_t> tempSizes2;

    size_t idx1 = 1;
    size_t idx2 = 1;
    int64_t accum1 = sizes1[0];
    int64_t accum2 = sizes2[0];
    tempAxes1.push_back(axesgroup1[0]);
    tempSizes1.push_back(sizes1[0]);
    tempAxes2.push_back(axesgroup2[0]);
    tempSizes2.push_back(sizes2[0]);

    while (idx1 < axesgroup1.size() || idx2 < axesgroup2.size()) {
      if (accum1 == accum2) {
        groupedAxes1.push_back(tempAxes1);
        groupedAxes2.push_back(tempAxes2);

        tempAxes1.clear();
        tempSizes1.clear();
        tempAxes2.clear();
        tempSizes2.clear();
        accum1 = sizes1[idx1];
        tempAxes1.push_back(axesgroup1[idx1]);
        tempSizes1.push_back(sizes1[idx1]);
        accum2 = sizes2[idx2];
        tempAxes2.push_back(axesgroup2[idx2]);
        tempSizes2.push_back(sizes2[idx2]);

        idx1++;
        idx2++;
      } else if (accum1 < accum2) {
        accum1 *= sizes1[idx1];
        tempAxes1.push_back(axesgroup1[idx1]);
        tempSizes1.push_back(sizes1[idx1]);
        idx1++;
      } else if (accum1 > accum2) {
        accum2 *= sizes2[idx2];
        tempAxes2.push_back(axesgroup2[idx2]);
        tempSizes2.push_back(sizes2[idx2]);
        idx2++;
      }
    }

    if (idx1 == axesgroup1.size() || idx2 == axesgroup2.size()) {
      while (idx1 < axesgroup1.size()) {
        tempAxes1.push_back(axesgroup1[idx1]);
        tempSizes1.push_back(sizes1[idx1]);
        idx1++;
      }
      while (idx2 < axesgroup2.size()) {
        tempAxes2.push_back(axesgroup2[idx2]);
        tempSizes2.push_back(sizes2[idx2]);
        idx2++;
      }
      groupedAxes1.push_back(tempAxes1);
      groupedAxes2.push_back(tempAxes2);
    }
    result.groupedAxes1 = groupedAxes1;
    result.groupedAxes2 = groupedAxes2;
    return result;
  }

  std::optional<FinestDecompositionResult> tryUnifySingleAxisCases(const SmallVector<std::string> &axes1,
                                                                   const SmallVector<std::string> &axes2) {
    if (axes1.size() == 1 && axes2.size() == 1) {
      FinestDecompositionResult r;
      r.finestAxes.push_back(globalReplaceAxis(axes1[0], axes2[0]));
      return r;
    }
    if (axes1.size() == 1) {
      FinestDecompositionResult r;
      updateDecomposition(axes1[0], axes2);
      r.finestAxes.append(axes2);
      return r;
    }
    if (axes2.size() == 1) {
      FinestDecompositionResult r;
      updateDecomposition(axes2[0], axes1);
      r.finestAxes.append(axes1);
      return r;
    }
    return std::nullopt;
  }

  void skipLeadingSizeOne(const AxisSideInfo &side, AxisCursor &cur) {
    while (cur.size == 1 && cur.idx < static_cast<int64_t>(side.axes.size())) {
      cur.idx++;
      cur.axis = side.axes[cur.idx];
      cur.size = side.sizes[cur.idx];
    }
  }

  void advanceCursorsPastMergedAxis(const AxisSideInfo &side1, const AxisSideInfo &side2, AxisCursor &cur1,
                                    AxisCursor &cur2) {
    cur1.idx++;
    cur2.idx++;
    if (cur1.idx < static_cast<int64_t>(side1.axes.size())) {
      cur1.axis = side1.axes[cur1.idx];
      cur1.size = side1.sizes[cur1.idx];
    }
    if (cur2.idx < static_cast<int64_t>(side2.axes.size())) {
      cur2.axis = side2.axes[cur2.idx];
      cur2.size = side2.sizes[cur2.idx];
    }
  }

  bool mergeSmallerAxis(const AxisSideInfo &side1, const AxisSideInfo &side2, AxisCursor &cur1, AxisCursor &cur2,
                        FinestDecompositionResult &result) {
    const bool smallFirst = cur1.size < cur2.size;
    int64_t smallSize = smallFirst ? cur1.size : cur2.size;
    int64_t largeSize = smallFirst ? cur2.size : cur1.size;
    const auto &smallAxes = smallFirst ? side1.axes : side2.axes;
    const auto &smallSizes = smallFirst ? side1.sizes : side2.sizes;
    int64_t &smallIdx = smallFirst ? cur1.idx : cur2.idx;
    std::string &smallAxis = smallFirst ? cur1.axis : cur2.axis;
    std::string &largeAxis = smallFirst ? cur2.axis : cur1.axis;

    int64_t tmpSize = smallSize;
    SmallVector<std::string> tmpAxis = {smallAxis};
    while (smallIdx + 1 < static_cast<int64_t>(smallAxes.size())) {
      if (tmpSize * smallSizes[smallIdx + 1] >= largeSize) {
        break;
      }
      tmpSize *= smallSizes[smallIdx + 1];
      tmpAxis.push_back(smallAxes[smallIdx + 1]);
      smallIdx++;
    }
    int64_t remainder = largeSize % tmpSize;

    if (remainder != 0) {
      result.finestAxes.clear();
      result.success = false;
      result.finestAxes.append(side1.sizes[0] < side2.sizes[0] ? side1.axes : side2.axes);
      return false;
    }
    int64_t newdimSize = largeSize / tmpSize;
    if (newdimSize == 1) {
      advanceCursorsPastMergedAxis(side1, side2, cur1, cur2);
      return true;
    }
    std::string newdim = createNewSymbolicDim(newdimSize);
    tmpAxis.push_back(newdim);
    updateDecomposition(largeAxis, tmpAxis);
    largeAxis = newdim;
    smallAxis = newdim;
    if (smallFirst) {
      cur2.size = newdimSize;
      if (smallIdx + 1 < static_cast<int64_t>(side1.axes.size())) {
        cur1.axis = side1.axes[smallIdx + 1];
        cur1.size = side1.sizes[smallIdx + 1];
        cur1.idx = smallIdx + 1;
      } else {
        cur1.axis = newdim;
        cur1.size = newdimSize;
      }
    } else {
      cur1.size = newdimSize;
      if (smallIdx + 1 < static_cast<int64_t>(side2.axes.size())) {
        cur2.axis = side2.axes[smallIdx + 1];
        cur2.size = side2.sizes[smallIdx + 1];
        cur2.idx = smallIdx + 1;
      } else {
        cur2.axis = newdim;
        cur2.size = newdimSize;
      }
    }
    return true;
  }

  FinestDecompositionResult unifySlicesToFinest(const SmallVector<std::string> &axes1,
                                                const SmallVector<std::string> &axes2) {
    SmallVector<int64_t> sizes1 = getAxesSizes(axes1);
    SmallVector<int64_t> sizes2 = getAxesSizes(axes2);
    FinestDecompositionResult result;
    result.success = true;

    if (auto trivial = tryUnifySingleAxisCases(axes1, axes2)) {
      return *trivial;
    }

    AxisSideInfo side1{axes1, sizes1};
    AxisSideInfo side2{axes2, sizes2};
    AxisCursor cur1{axes1[0], sizes1[0], 0};
    AxisCursor cur2{axes2[0], sizes2[0], 0};
    skipLeadingSizeOne(side1, cur1);
    skipLeadingSizeOne(side2, cur2);

    while (cur1.idx < static_cast<int64_t>(axes1.size()) && cur2.idx < static_cast<int64_t>(axes2.size())) {
      if (!mergeSmallerAxis(side1, side2, cur1, cur2, result)) {
        return result;
      }
    }

    SmallVector<std::string> tail;
    std::string parentAxis;
    if (cur1.size > cur2.size) {
      tail.push_back(cur2.axis);
      parentAxis = cur1.axis;
    } else {
      tail.push_back(cur1.axis);
      parentAxis = cur2.axis;
    }
    for (; cur1.idx < static_cast<int64_t>(axes1.size()); cur1.idx++) {
      tail.push_back(axes1[cur1.idx]);
    }
    for (; cur2.idx < static_cast<int64_t>(axes2.size()); cur2.idx++) {
      tail.push_back(axes2[cur2.idx]);
    }
    updateDecomposition(parentAxis, tail);
    return result;
  }

  FinestDecompositionResult unifyAxesGroupsToFinest(const SmallVector<std::string> &axesgroup1,
                                                    const SmallVector<std::string> &axesgroup2) {
    FinestDecompositionResult result;

    if (axesgroup1.empty() && axesgroup2.empty()) {
      return result;
    }
    SmallVector<std::string> expandedaxesgroup1 = expandGroupedAxes(axesgroup1);
    SmallVector<std::string> expandedaxesgroup2 = expandGroupedAxes(axesgroup2);

    // This judgment may need to be improved in the future by the expression of dynamic axis length
    SmallVector<std::string> dynAxes1;
    SmallVector<std::string> dynAxes2;
    for (const auto &axis : expandedaxesgroup1) {
      if (axisSizes.lookup(axis) == ShapedType::kDynamic) {
        dynAxes1.push_back(axis);
      }
    }
    for (const auto &axis : expandedaxesgroup2) {
      if (axisSizes.lookup(axis) == ShapedType::kDynamic) {
        dynAxes2.push_back(axis);
      }
    }
    if (dynAxes1 != dynAxes2) {
      // static axes being broken by dynamic axes should also return false.
      result.success = false;
      result.finestAxes = expandedaxesgroup2;
      return result;
    }

    FinestSlices Slices = unifyAxesGroupsToSlices(expandedaxesgroup1, expandedaxesgroup2);
    SmallVector<std::string> finestAxes;
    for (size_t i = 0; i < Slices.groupedAxes1.size(); i++) {
      FinestDecompositionResult tmpresult = unifySlicesToFinest(Slices.groupedAxes1[i], Slices.groupedAxes2[i]);
      if (!tmpresult.success) {
        result.success = false;
      }
      if (tmpresult.finestAxes.empty()) {
        tmpresult.finestAxes = expandGroupedAxes(Slices.groupedAxes1[i]);
      }
      finestAxes.append(tmpresult.finestAxes);
    }
    result.finestAxes = finestAxes;
    return result;
  }

  void updateDecomposition(const std::string &parentAxis, const SmallVector<std::string> &childAxes) {
    SmallVector<std::string> newChildAxes;
    std::copy_if(childAxes.begin(), childAxes.end(), std::back_inserter(newChildAxes),
                 [](const std::string &axis) { return axis != "1"; });
    if (newChildAxes.empty() || newChildAxes[0] == parentAxis) {
      return;
    }
    if (newChildAxes.size() == 1) {
      globalReplaceAxis(parentAxis, newChildAxes[0]);
      return;
    }
    auto existingIt = decompositions.find(parentAxis);
    if (existingIt != decompositions.end()) {
      FinestDecompositionResult result = unifyAxesGroupsToFinest(existingIt->second, newChildAxes);
      decompositions[parentAxis] = result.finestAxes;
      return;
    }
    decompositions[parentAxis] = newChildAxes;
  }

  std::string createNewSymbolicDim(int64_t dimSize, bool isPreservedOne = false) {
    if (dimSize == 1 && !isPreservedOne) {
      return "1";
    }
    std::string axis = manager.newSymbolicDim();
    axisSizes[axis] = dimSize;
    return axis;
  }

  Type updateValueSymbolicShape(Value v, const SmallVector<std::string> &newShape) {
    Type newType = manager.updateSymbolicShape(v.getType(), newShape);
    v.setType(newType);
    return newType;
  }

  Type removeValueSymbolicShape(Value v) {
    Type newType = manager.removeSymbolicShape(v.getType());
    v.setType(newType);
    return newType;
  }

  [[nodiscard]] SmallVector<std::string> getValueSymbolicShape(Value v) const {
    return manager.getSymbolicShapeAutoComplete(v.getType());
  }

  void globalReplaceAxisUpdateValueTypes(const std::string &oldAxis, const std::string &newAxis) {
    for (Value v : ValuesinFunc) {
      bool needUpdate = false;
      SmallVector<std::string> newSymShape;
      auto symShape = manager.getSymbolicShapeAutoComplete(v.getType());
      for (const std::string &sym : symShape) {
        bool isOld = sym == oldAxis;
        needUpdate |= isOld;
        newSymShape.push_back(isOld ? newAxis : sym);
      }
      if (needUpdate) {
        Type newType = manager.updateSymbolicShape(v.getType(), newSymShape);
        v.setType(newType);
      }
    }
  }

  void globalReplaceAxisDS(const std::string &oldAxis, const std::string &newAxis) {
    auto oldkeyIt = decompositions.find(oldAxis);
    if (oldkeyIt != decompositions.end()) {
      updateDecomposition(newAxis, oldkeyIt->second);
      decompositions.erase(oldkeyIt);
    }
    for (auto &entry : decompositions) {
      std::replace(entry.second.begin(), entry.second.end(), oldAxis, newAxis);
    }
    for (auto &entry : affineMapSymDims) {
      std::replace(entry.second.begin(), entry.second.end(), oldAxis, newAxis);
    }
    for (auto &entry : unbreakableAxis) {
      std::replace(entry.second.begin(), entry.second.end(), oldAxis, newAxis);
    }
    for (auto &opRecs : subviewPreExpandPlans) {
      for (SubviewAxisTargetExpandRecord &rec : opRecs.second) {
        std::replace(rec.inputFinalAxes.begin(), rec.inputFinalAxes.end(), oldAxis, newAxis);
        std::replace(rec.outputFinalAxes.begin(), rec.outputFinalAxes.end(), oldAxis, newAxis);
      }
    }
    for (auto &entry : subviewOldSrcSymShape) {
      std::replace(entry.second.begin(), entry.second.end(), oldAxis, newAxis);
    }
    auto dynIt = dynSymtoArgDim.find(oldAxis);
    if (dynIt != dynSymtoArgDim.end() && dynIt->second.second == -1 && isa<BlockArgument>(dynIt->second.first)) {
      dynSymtoArgDim[newAxis] = dynIt->second;
    }
  }

  std::string globalReplaceAxis(const std::string &Axis1, const std::string &Axis2) {
    if (Axis1 == "1") {
      return "1";
    }
    int n1 = std::stoi(Axis1.substr(1));
    int n2 = std::stoi(Axis2.substr(1));
    if (n1 == n2) {
      return Axis1;
    }
    std::string newAxis = n1 < n2 ? Axis1 : Axis2;
    std::string oldAxis = n1 < n2 ? Axis2 : Axis1;

    if (manager.getLabel(newAxis) < manager.getLabel(oldAxis)) {
      manager.assignLabel(newAxis, manager.getLabel(oldAxis));
    }

    globalReplaceAxisUpdateValueTypes(oldAxis, newAxis);
    globalReplaceAxisDS(oldAxis, newAxis);
    recordAxisRename(oldAxis, newAxis);
    return newAxis;
  }

  void globalReplaceAxes(const SmallVector<std::string> &oldAxes, const SmallVector<std::string> &newAxes) {
    if (oldAxes.size() != newAxes.size()) {
      return;
    }
    for (size_t i = 0; i < oldAxes.size(); ++i) {
      globalReplaceAxis(oldAxes[i], newAxes[i]);
    }
  }

  void unifyAxesWithIdenticalDecompositions() {
    SmallVector<std::pair<std::string, SmallVector<std::string>>> entries;
    for (const auto &d : decompositions) {
      if (d.second.empty()) {
        continue;
      }
      entries.emplace_back(d.first().str(), d.second);
    }
    llvm::StringMap<SmallVector<std::string>> keyToParents;
    for (const auto &p : entries) {
      std::string key;
      for (size_t i = 0; i < p.second.size(); ++i) {
        if (i != 0u) {
          key.push_back('\0');
        }
        key.append(p.second[i]);
      }
      keyToParents[key].push_back(p.first);
    }
    for (auto &kv : keyToParents) {
      SmallVector<std::string> &parents = kv.second;
      llvm::sort(parents);
      parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
      if (parents.size() <= 1) {
        continue;
      }
      std::string canon = parents[0];
      for (size_t i = 1; i < parents.size(); ++i) {
        canon = globalReplaceAxis(canon, parents[i]);
      }
    }
  }

  std::string getOrCreateSymDimNameAndSize(const SmallVector<std::string> &rawGroup) {
    bool isAllOne = !std::any_of(rawGroup.begin(), rawGroup.end(), [](const std::string &axis) { return axis != "1"; });
    if (isAllOne) {
      return "1";
    }

    SmallVector<std::string> group;
    std::copy_if(rawGroup.begin(), rawGroup.end(), std::back_inserter(group),
                 [](const std::string &axis) { return axis != "1"; });
    int64_t groupSize = 1;
    std::string groupSymShape;

    for (const std::string &axis : group) {
      int64_t axisSize = axisSizes[axis];
      if (axisSize == ShapedType::kDynamic) {
        // assert: The result of collapsing a group of axes containing a dynamic axis must also be a dynamic axis
        groupSize = ShapedType::kDynamic;
        break;
      }
      groupSize *= axisSize;
    }

    if (group.size() == 1) {
      groupSymShape = group[0];
    } else {
      auto it = std::find_if(decompositions.begin(), decompositions.end(),
                             [&group](const auto &decomp) { return decomp.second == group; });
      if (it != decompositions.end()) {
        groupSymShape = it->getKey().str();
      } else {
        groupSymShape = createNewSymbolicDim(groupSize);
        axisSizes[groupSymShape] = groupSize;
        manager.assignLabel(groupSymShape, manager.getLabel(group[0]));
        decompositions[groupSymShape] = group;
      }
    }
    return groupSymShape;
  }

  SmallVector<std::string> computeTargetSymShape(Value value) {
    auto symShape = getValueSymbolicShape(value);
    if (symShape.empty()) {
      return {};
    }
    return computeTargetSymShape(symShape);
  }

  SmallVector<std::string> computeTargetSymShape(const SmallVector<std::string> &symShape) {
    return computeTargetSymShapeWithMapping(symShape).first;
  }

  std::pair<SmallVector<std::string>, SmallVector<std::pair<int64_t, int64_t>>> computeTargetSymShapeWithMapping(
    const SmallVector<std::string> &symShape) {
    SmallVector<std::string> flattenedAxes = expandGroupedAxes(symShape);
    if (flattenedAxes.empty()) {
      return {{}, {}};
    }

    SmallVector<int64_t> flattenedAxisToSymShapeIndex(flattenedAxes.size(), -1);
    int64_t currentPos = 0;
    for (size_t j = 0; j < symShape.size(); ++j) {
      SmallVector<std::string> expanded = expandAxisRecursively(symShape[j]);
      for (const std::string &a : expanded) {
        if (a != "1") {
          flattenedAxisToSymShapeIndex[currentPos++] = (int64_t)j;
        }
      }
    }

    llvm::StringMap<int> nameCount;
    for (const std::string &axis : flattenedAxes) {
      nameCount[axis]++;
    }

    SmallVector<SmallVector<std::string>> targetDimGroups;
    SmallVector<std::string> currentGroup;
    int64_t currentLabel = manager.getLabel(flattenedAxes[0]);
    int64_t nextGroupIdx = 0;
    SmallVector<std::pair<int64_t, int64_t>> duplicateAxisMapping;
    for (size_t i = 0; i < flattenedAxes.size(); ++i) {
      const std::string &axis = flattenedAxes[i];
      bool isDuplicateName = nameCount[axis] > 1;
      int64_t label = manager.getLabel(axis);

      if (isDuplicateName) {
        if (!currentGroup.empty()) {
          targetDimGroups.push_back(currentGroup);
          nextGroupIdx++;
          currentGroup.clear();
        }
        targetDimGroups.push_back({axis});
        duplicateAxisMapping.push_back(std::make_pair(flattenedAxisToSymShapeIndex[i], nextGroupIdx));
        nextGroupIdx++;
        if (i + 1 < flattenedAxes.size()) {
          currentLabel = manager.getLabel(flattenedAxes[i + 1]);
        }
      } else {
        if (label != currentLabel) {
          targetDimGroups.push_back(currentGroup);
          nextGroupIdx++;
          currentGroup.clear();
          currentLabel = label;
        }
        currentGroup.push_back(axis);
      }
    }
    if (!currentGroup.empty()) {
      targetDimGroups.push_back(currentGroup);
    }

    SmallVector<std::string> targetSymShape;
    for (const SmallVector<std::string> &group : targetDimGroups) {
      std::string targetSymDim = getOrCreateSymDimNameAndSize(group);
      targetSymShape.push_back(targetSymDim);
    }
    return {targetSymShape, duplicateAxisMapping};
  }

  Value CastToTargetSymShape(Value v, const SmallVector<std::string> &targetSymShape, PatternRewriter &rewriter,
                             Location loc) {
    auto symShape = getValueSymbolicShape(v);
    if (symShape == targetSymShape) {
      return v;
    }
    Type targetTy = manager.updateSymbolicShape(v.getType(), targetSymShape);
    auto castOp = rewriter.create<memref::MemorySpaceCastOp>(loc, targetTy, v);
    entryMaterializedOps.insert(castOp);
    return castOp.getResult();
  }

  enum class MemRefStrideInheritKind { CollapseShape, ExpandShape };

  struct StrideInheritInfo {
    const SmallVector<ReassociationIndices> &reassociation;
    MemRefStrideInheritKind kind;
  };

  struct ReshapeDescriptor {
    const SmallVector<std::string> &inputSymshape;
    const SmallVector<std::string> &targetSymShape;
    const SmallVector<std::string> &finestAxes;
    const SmallVector<std::string> &inputStripped;
    const SmallVector<std::string> &targetStripped;
    int64_t input1Num;
    int64_t target1Num;
    Type elementType;
  };

  bool memrefTryFillStridesExpandShape(ArrayRef<int64_t> targetShape, ArrayRef<int64_t> inputStrides,
                                       const SmallVector<ReassociationIndices> &reassociation,
                                       const SmallVector<std::string> &inputSymShape,
                                       SmallVector<int64_t> &targetStrides) const {
    auto symAxisIsUnit = [this, inputSymShape](int64_t dimIndex) {
      const std::string &axis = inputSymShape[static_cast<size_t>(dimIndex)];
      return axis == "1" || axisSizes.lookup(axis) == 1;
    };
    if (reassociation.size() != inputStrides.size()) {
      return false;
    }
    targetStrides.assign(targetShape.size(), ShapedType::kDynamic);
    for (size_t c = 0; c < reassociation.size(); ++c) {
      const ReassociationIndices &group = reassociation[c];
      if (group.empty()) {
        continue;
      }
      int64_t sIn = inputStrides[c];
      int gp = -1;
      for (int i = static_cast<int>(group.size()) - 1; i >= 0; --i) {
        if (!symAxisIsUnit(group[static_cast<size_t>(i)])) {
          gp = i;
          break;
        }
      }
      if (gp < 0) {
        gp = static_cast<int>(group.size()) - 1;
      }
      auto innerNu = static_cast<size_t>(gp);
      targetStrides[group[innerNu]] = sIn;
      for (size_t i = innerNu + 1; i < group.size(); ++i) {
        targetStrides[group[i]] = sIn;
      }
      for (int i = gp - 1; i >= 0; --i) {
        int64_t innerDim = group[static_cast<size_t>(i + 1)];
        int64_t outerDim = group[static_cast<size_t>(i)];
        int64_t innerSize = targetShape[static_cast<size_t>(innerDim)];
        if (innerSize == ShapedType::kDynamic) {
          return false;
        }
        int64_t innerStride = targetStrides[static_cast<size_t>(innerDim)];
        if (innerStride == ShapedType::kDynamic) {
          return false;
        }
        targetStrides[static_cast<size_t>(outerDim)] = innerStride * innerSize;
      }
    }
    return true;
  }

  void memrefFillStridesCollapseShape(ArrayRef<int64_t> inputShape, ArrayRef<int64_t> inputStrides,
                                      const SmallVector<ReassociationIndices> &reassociation,
                                      SmallVector<int64_t> &targetStrides) const {
    targetStrides.clear();
    targetStrides.reserve(reassociation.size());
    for (const ReassociationIndices &group : reassociation) {
      if (group.empty()) {
        continue;
      }
      ArrayRef<int64_t> ref = llvm::ArrayRef(group);
      while (ref.size() > 1 && !ShapedType::isDynamic(inputShape[ref.back()]) && inputShape[ref.back()] == 1) {
        ref = ref.drop_back();
      }
      if (!ShapedType::isDynamic(inputShape[ref.back()]) || ref.size() == 1) {
        targetStrides.push_back(inputStrides[ref.back()]);
      } else {
        targetStrides.push_back(ShapedType::kDynamic);
      }
    }
  }

  Type getMemRefTypeWithInheritedStrides(ArrayRef<int64_t> targetShape, Type elementType, MemRefType inputType,
                                         const SmallVector<std::string> &inputSymShape,
                                         const StrideInheritInfo &inheritInfo) {
    auto stridedLayout = dyn_cast<StridedLayoutAttr>(inputType.getLayout());
    if (!stridedLayout) {
      return MemRefType::get(targetShape, elementType);
    }
    ArrayRef<int64_t> inputStrides = stridedLayout.getStrides();
    int64_t inputOffset = stridedLayout.getOffset();
    SmallVector<int64_t> targetStrides;
    switch (inheritInfo.kind) {
      case MemRefStrideInheritKind::ExpandShape:
        if (!memrefTryFillStridesExpandShape(targetShape, inputStrides, inheritInfo.reassociation, inputSymShape,
                                             targetStrides)) {
          return MemRefType::get(targetShape, elementType);
        }
        break;
      case MemRefStrideInheritKind::CollapseShape:
        memrefFillStridesCollapseShape(inputType.getShape(), inputStrides, inheritInfo.reassociation, targetStrides);
        break;
    }
    if (targetStrides.size() != targetShape.size()) {
      return MemRefType::get(targetShape, elementType);
    }
    auto newLayout = StridedLayoutAttr::get(inputType.getContext(), inputOffset, targetStrides);
    return MemRefType::get(targetShape, elementType, newLayout, inputType.getMemorySpace());
  }

  void buildDynamicReassociation(ReassociationIndices &group, size_t &fineInd, const std::string &coarseAxis,
                                 const SmallVector<std::string> &fineShape) {
    SmallVector<std::string> targetGroupFinestShape = expandAxisRecursively(coarseAxis);
    SmallVector<std::string> tmpGroupFinestShape;
    while (tmpGroupFinestShape != targetGroupFinestShape) {
      if (axisSizes[fineShape[fineInd]] == 1) {
        group.push_back(static_cast<int64_t>(fineInd++));
        continue;
      }
      tmpGroupFinestShape.append(expandAxisRecursively(fineShape[fineInd]));
      group.push_back(static_cast<int64_t>(fineInd));
      fineInd++;
    }
  }

  SmallVector<ReassociationIndices> buildReassociation(const SmallVector<std::string> &coarseShape,
                                                       const SmallVector<std::string> &fineShape) {
    SmallVector<ReassociationIndices> reassociation;
    int64_t tmpTargetSize = 1;
    size_t fineInd = 0;
    for (size_t coarseInd = 0; coarseInd < coarseShape.size(); ++coarseInd) {
      ReassociationIndices group;
      int64_t coarseSize = axisSizes[coarseShape[coarseInd]];
      if (coarseSize == ShapedType::kDynamic) {
        buildDynamicReassociation(group, fineInd, coarseShape[coarseInd], fineShape);
      }
      while (tmpTargetSize < coarseSize) {
        group.push_back(static_cast<int64_t>(fineInd));
        tmpTargetSize *= axisSizes[fineShape[fineInd]];
        fineInd++;
      }

      while (coarseInd == coarseShape.size() - 1 && fineInd < fineShape.size()) {
        group.push_back(static_cast<int64_t>(fineInd));
        fineInd++;
      }
      reassociation.push_back(group);
      tmpTargetSize = 1;
    }
    return reassociation;
  }

  void stripOnesFromShape(const SmallVector<std::string> &symShape, SmallVector<std::string> &stripped,
                          int64_t &oneCount) {
    oneCount = 0;
    for (const auto &axis : symShape) {
      if (axis != "1") {
        stripped.push_back(axis);
      } else {
        oneCount++;
      }
    }
  }

  Value materializeReshapeDimValue(const std::string &symAxis, Type i64Ty, PatternRewriter &rewriter, Location loc) {
    auto [src, idx] = dynSymtoArgDim[symAxis];
    if (idx == -1) {
      if (src.getType() != i64Ty) {
        auto castOp = rewriter.create<arith::IndexCastOp>(loc, i64Ty, src);
        entryMaterializedOps.insert(castOp);
        return castOp.getResult();
      }
      return src;
    }
    auto dimOp = rewriter.create<memref::DimOp>(loc, src, idx);
    entryMaterializedOps.insert(dimOp);
    Value dimVal = dimOp.getResult();
    if (dimVal.getType() != i64Ty) {
      auto castOp = rewriter.create<arith::IndexCastOp>(loc, i64Ty, dimVal);
      entryMaterializedOps.insert(castOp);
      return castOp.getResult();
    }
    return dimVal;
  }

  SmallVector<Operation *> reshapeWithMemref(Value newRet, const SmallVector<std::string> &targetSymShape,
                                             Type elementType, PatternRewriter &rewriter, Location loc) {
    SmallVector<Operation *> ops;
    SmallVector<int64_t> targetSizes = getAxesSizes(targetSymShape);
    auto rank = static_cast<int64_t>(targetSymShape.size());
    // Unify the shape value to i64 for now, modify if needed later
    auto i64Ty = rewriter.getI64Type();
    auto shapeMemrefTy = MemRefType::get({rank}, i64Ty);
    Value shapeMemref = rewriter.create<memref::AllocOp>(loc, shapeMemrefTy);
    entryMaterializedOps.insert(shapeMemref.getDefiningOp());
    for (int64_t i = 0; i < rank; ++i) {
      Value dimVal;
      if (targetSizes[i] != ShapedType::kDynamic) {
        auto cstOp = rewriter.create<arith::ConstantOp>(loc, i64Ty, rewriter.getIntegerAttr(i64Ty, targetSizes[i]));
        entryMaterializedOps.insert(cstOp);
        dimVal = cstOp.getResult();
      } else {
        dimVal = materializeReshapeDimValue(targetSymShape[i], i64Ty, rewriter, loc);
      }
      auto indexCst = rewriter.create<arith::ConstantIndexOp>(loc, i);
      entryMaterializedOps.insert(indexCst);
      auto storeOp = rewriter.create<memref::StoreOp>(loc, dimVal, shapeMemref, ValueRange{indexCst});
      entryMaterializedOps.insert(storeOp);
    }
    Type targetRetType = manager.updateSymbolicShape(MemRefType::get(targetSizes, elementType), targetSymShape);
    auto reshapeOp = rewriter.create<memref::ReshapeOp>(loc, targetRetType, newRet, shapeMemref);
    entryMaterializedOps.insert(reshapeOp);
    ops.push_back(reshapeOp);
    Value newOut = CastToTargetSymShape(reshapeOp.getResult(), targetSymShape, rewriter, loc);
    ops.push_back(newOut.getDefiningOp());
    return ops;
  }

  std::optional<SmallVector<Operation *>> ExpandOrCollapseOnly(Value newRet, const ReshapeDescriptor &desc,
                                                               PatternRewriter &rewriter, Location loc) {
    SmallVector<Operation *> ops;
    if (desc.input1Num == 0 && desc.finestAxes == desc.targetStripped) {
      auto reassociation = buildReassociation(desc.inputSymshape, desc.targetSymShape);
      Type expandTargetType = getMemRefTypeWithInheritedStrides(
        getAxesSizes(desc.targetSymShape), desc.elementType, cast<MemRefType>(newRet.getType()), desc.targetSymShape,
        StrideInheritInfo{reassociation, MemRefStrideInheritKind::ExpandShape});
      expandTargetType = manager.updateSymbolicShape(expandTargetType, desc.inputSymshape);
      auto expandOp = rewriter.create<memref::ExpandShapeOp>(loc, expandTargetType, newRet, reassociation);
      ops.push_back(expandOp);
      entryMaterializedOps.insert(expandOp);
      ops.push_back(CastToTargetSymShape(expandOp.getResult(), desc.targetSymShape, rewriter, loc).getDefiningOp());
      return ops;
    }
    if ((desc.target1Num == 0 && desc.finestAxes == desc.inputStripped) ||
        (desc.inputStripped == desc.targetSymShape)) {
      auto reassociation = buildReassociation(desc.targetSymShape, desc.inputSymshape);
      auto inputMemRefTy = cast<MemRefType>(newRet.getType());
      Type collapseTargetType = getMemRefTypeWithInheritedStrides(
        getAxesSizes(desc.targetSymShape), desc.elementType, inputMemRefTy, desc.inputSymshape,
        StrideInheritInfo{reassociation, MemRefStrideInheritKind::CollapseShape});
      collapseTargetType = manager.updateSymbolicShape(collapseTargetType, desc.inputSymshape);
      auto collapseOp = rewriter.create<memref::CollapseShapeOp>(loc, collapseTargetType, newRet, reassociation);
      ops.push_back(collapseOp);
      entryMaterializedOps.insert(collapseOp);
      ops.push_back(CastToTargetSymShape(collapseOp.getResult(), desc.targetSymShape, rewriter, loc).getDefiningOp());
      return ops;
    }
    return std::nullopt;
  }

  SmallVector<Operation *> buildReshapes(Value &newRet, const ReshapeDescriptor &desc, PatternRewriter &rewriter,
                                         Location loc) {
    SmallVector<Operation *> ops;
    if (desc.input1Num > 0) {
      auto reassociation = buildReassociation(desc.inputStripped, desc.inputSymshape);
      Type collapseTargetType = getMemRefTypeWithInheritedStrides(
        getAxesSizes(desc.inputStripped), desc.elementType, cast<MemRefType>(newRet.getType()), desc.inputSymshape,
        StrideInheritInfo{reassociation, MemRefStrideInheritKind::CollapseShape});
      collapseTargetType = manager.updateSymbolicShape(collapseTargetType, desc.inputSymshape);
      auto collapseOp = rewriter.create<memref::CollapseShapeOp>(loc, collapseTargetType, newRet, reassociation);
      ops.push_back(collapseOp);
      newRet = collapseOp.getResult();
      entryMaterializedOps.insert(collapseOp);
    }
    if (desc.inputStripped != desc.finestAxes) {
      auto reassociation = buildReassociation(desc.inputStripped, desc.finestAxes);
      Type expandTargetType = getMemRefTypeWithInheritedStrides(
        getAxesSizes(desc.finestAxes), desc.elementType, cast<MemRefType>(newRet.getType()), desc.finestAxes,
        StrideInheritInfo{reassociation, MemRefStrideInheritKind::ExpandShape});
      expandTargetType = manager.updateSymbolicShape(expandTargetType, desc.inputSymshape);
      auto expandOp = rewriter.create<memref::ExpandShapeOp>(loc, expandTargetType, newRet, reassociation);
      ops.push_back(expandOp);
      newRet = expandOp.getResult();
      entryMaterializedOps.insert(expandOp);
    }
    if (desc.finestAxes != desc.targetStripped) {
      auto reassociation = buildReassociation(desc.targetStripped, desc.finestAxes);
      Type collapseTargetType = getMemRefTypeWithInheritedStrides(
        getAxesSizes(desc.targetStripped), desc.elementType, cast<MemRefType>(newRet.getType()), desc.finestAxes,
        StrideInheritInfo{reassociation, MemRefStrideInheritKind::CollapseShape});
      collapseTargetType = manager.updateSymbolicShape(collapseTargetType, desc.inputSymshape);
      auto collapseOp = rewriter.create<memref::CollapseShapeOp>(loc, collapseTargetType, newRet, reassociation);
      ops.push_back(collapseOp);
      newRet = collapseOp.getResult();
      entryMaterializedOps.insert(collapseOp);
    }
    if (desc.targetStripped != desc.targetSymShape) {
      auto reassociation = buildReassociation(desc.targetStripped, desc.targetSymShape);
      Type expandTargetType = getMemRefTypeWithInheritedStrides(
        getAxesSizes(desc.targetSymShape), desc.elementType, cast<MemRefType>(newRet.getType()), desc.targetSymShape,
        StrideInheritInfo{reassociation, MemRefStrideInheritKind::ExpandShape});
      expandTargetType = manager.updateSymbolicShape(expandTargetType, desc.inputSymshape);
      auto expandOp = rewriter.create<memref::ExpandShapeOp>(loc, expandTargetType, newRet, reassociation);
      ops.push_back(expandOp);
      newRet = expandOp.getResult();
      entryMaterializedOps.insert(expandOp);
    }
    ops.push_back(CastToTargetSymShape(newRet, desc.targetSymShape, rewriter, loc).getDefiningOp());
    return ops;
  }

  SmallVector<Operation *> reshapeValueToSymShape(Value newRet, const SmallVector<std::string> &targetSymShape,
                                                  PatternRewriter &rewriter, Location loc) {
    SmallVector<Operation *> ops;
    SmallVector<std::string> inputSymshape = getValueSymbolicShape(newRet);
    auto elementType = cast<MemRefType>(newRet.getType()).getElementType();

    if (inputSymshape == targetSymShape) {
      return ops;
    }

    if (inputSymshape.empty()) {
      Type newType =
        manager.updateSymbolicShape(MemRefType::get(getAxesSizes(targetSymShape), elementType), inputSymshape);
      SmallVector<ReassociationIndices> reassociation;
      auto expandOp = rewriter.create<memref::ExpandShapeOp>(loc, newType, newRet, reassociation);
      ops.push_back(expandOp);
      entryMaterializedOps.insert(expandOp);
      ops.push_back(CastToTargetSymShape(expandOp.getResult(), targetSymShape, rewriter, loc).getDefiningOp());
      return ops;
    }
    if (targetSymShape.empty()) {
      auto inputMemRefTy = cast<MemRefType>(newRet.getType());
      // Use an identity layout for zero-offset collapses. A non-zero offset
      // must be preserved because it is part of the scalar memref layout.
      Type newType = MemRefType::get(ArrayRef<int64_t>{}, elementType, MemRefLayoutAttrInterface{},
                                     inputMemRefTy.getMemorySpace());
      if (auto stridedLayout = dyn_cast<StridedLayoutAttr>(inputMemRefTy.getLayout())) {
        if (stridedLayout.getOffset() != 0) {
          auto scalarLayout = StridedLayoutAttr::get(inputMemRefTy.getContext(), stridedLayout.getOffset(),
                                                     ArrayRef<int64_t>{});
          newType = MemRefType::get(ArrayRef<int64_t>{}, elementType, scalarLayout,
                                    inputMemRefTy.getMemorySpace());
        }
      }
      newType = manager.updateSymbolicShape(newType, inputSymshape);
      SmallVector<ReassociationIndices> reassociation;
      auto collapseOp = rewriter.create<memref::CollapseShapeOp>(loc, cast<MemRefType>(newType), newRet, reassociation);
      ops.push_back(collapseOp);
      entryMaterializedOps.insert(collapseOp);
      ops.push_back(CastToTargetSymShape(collapseOp.getResult(), targetSymShape, rewriter, loc).getDefiningOp());
      return ops;
    }

    auto unifyResult = unifyAxesGroupsToFinest(inputSymshape, targetSymShape);
    if (!unifyResult.success) {
      return reshapeWithMemref(newRet, targetSymShape, elementType, rewriter, loc);
    }

    SmallVector<std::string> finestAxes = unifyResult.finestAxes;
    SmallVector<std::string> inputStripped;
    SmallVector<std::string> targetStripped;
    int64_t input1Num = 0;
    int64_t target1Num = 0;
    stripOnesFromShape(inputSymshape, inputStripped, input1Num);
    stripOnesFromShape(targetSymShape, targetStripped, target1Num);

    if (auto early = ExpandOrCollapseOnly(newRet,
                                          ReshapeDescriptor{inputSymshape, targetSymShape, finestAxes, inputStripped,
                                                            targetStripped, input1Num, target1Num, elementType},
                                          rewriter, loc)) {
      return *early;
    }

    Value midRet = newRet;
    auto tailOps = buildReshapes(midRet,
                                 ReshapeDescriptor{inputSymshape, targetSymShape, finestAxes, inputStripped,
                                                   targetStripped, input1Num, target1Num, elementType},
                                 rewriter, loc);
    ops.append(tailOps);
    return ops;
  }

  void applyUnbreakableSymDimLabels(const std::string &symDim) {
    SmallVector<std::string> flat = expandAxisRecursively(symDim);
    if (flat.size() == 1) {
      (void)manager.assignLabel(flat[0]);
      return;
    }
    for (size_t i = 1; i < flat.size(); ++i) {
      if (manager.getLabel(flat[i]) != manager.getLabel(flat[i - 1])) {
        isSupported = false;
        return;
      }
    }
    int64_t newLabel = manager.assignLabel(flat[0]);
    for (size_t i = 1; i < flat.size(); ++i) {
      manager.assignLabel(flat[i], newLabel);
    }
    return;
  }

  bool isSupportedOp(Operation *op) const { return getOpAdapterRegistry().get(op) != nullptr; }
  void unifyToFinestAxes(Operation *op) {
    if (const OpAdapter *a = getOpAdapterRegistry().get(op)) {
      a->unifyToFinestAxes(op, *this);
    }
  }
  void assignLabels(Operation *op) {
    if (const OpAdapter *a = getOpAdapterRegistry().get(op)) {
      a->assignLabels(op, *this);
    }
  }
  void rewrite(Operation *op, PatternRewriter &rewriter) {
    if (const OpAdapter *a = getOpAdapterRegistry().get(op)) {
      a->rewrite(op, *this, rewriter);
    }
  }
};

static Value reshapeValuePreservingRecordedUnitAxes(ShapeNormalState &state, PatternRewriter &rewriter, Operation *op,
                                                    Value newValue);

static void collectDefiningOpsPostOrder(Value value, SmallVectorImpl<Operation *> &ops,
                                        llvm::SmallPtrSetImpl<Operation *> &visited) {
  Operation *def = value.getDefiningOp();
  if (!def || !visited.insert(def).second) {
    return;
  }
  for (Value operand : def->getOperands()) {
    if (operand.getDefiningOp()) {
      collectDefiningOpsPostOrder(operand, ops, visited);
    }
  }
  ops.push_back(def);
}

static void hoistValueDefBeforeOp(Value value, Operation *beforeOp) {
  Operation *def = value.getDefiningOp();
  if (!def || !beforeOp || def->getBlock() != beforeOp->getBlock() || def->isBeforeInBlock(beforeOp)) {
    return;
  }
  SmallVector<Operation *, kSmallVectorSizeEight> opsToMove;
  llvm::SmallPtrSet<Operation *, kSmallVectorSizeEight> visited;
  collectDefiningOpsPostOrder(value, opsToMove, visited);
  for (Operation *opToMove : opsToMove) {
    assert(opToMove != beforeOp && "dim value defining op chain must not include target alloc");
    opToMove->moveBefore(beforeOp);
  }
}

struct AllocAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::AllocOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto alloc = cast<memref::AllocOp>(op);
    Value result = alloc.getResult();
    auto resultType = dyn_cast<MemRefType>(result.getType());
    if (!resultType) {
      return;
    }
    auto dynSizes = alloc.getDynamicSizes();
    size_t dynIdx = 0;
    SmallVector<std::string> symShape;
    for (int64_t i = 0; i < resultType.getRank(); ++i) {
      int64_t dimSize = resultType.getDimSize(i);
      std::string sym = state.createNewSymbolicDim(dimSize);
      symShape.push_back(sym);
      if (dimSize == ShapedType::kDynamic && dynIdx < dynSizes.size() &&
          state.dynSymtoArgDim.find(sym) == state.dynSymtoArgDim.end()) {
        if (auto dimOp = dyn_cast<memref::DimOp>(dynSizes[dynIdx].getDefiningOp())) {
          auto cstOp = dimOp.getIndex().getDefiningOp<arith::ConstantOp>();
          assert(cstOp && "dim index must be constant");
          int64_t idxVal = cast<IntegerAttr>(cstOp.getValue()).getValue().getSExtValue();
          state.dynSymtoArgDim[sym] = std::make_pair(dimOp.getSource(), idxVal);
        } else {
          state.dynSymtoArgDim[sym] = std::make_pair(dynSizes[dynIdx], static_cast<int64_t>(-1));
        }
        dynIdx++;
      }
    }
    state.updateValueSymbolicShape(result, symShape);
    state.ValuesinFunc.insert(result);
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto alloc = cast<memref::AllocOp>(op);
    Location loc = op->getLoc();
    Value oldResult = alloc.getResult();
    SmallVector<std::string> targetSymShape = state.computeTargetSymShape(oldResult);
    SmallVector<int64_t> targetShape = state.getAxesSizes(targetSymShape);
    auto oldResultTy = cast<MemRefType>(oldResult.getType());
    MemRefType newResultType = MemRefType::get(targetShape, oldResultTy.getElementType());
    newResultType = cast<MemRefType>(state.manager.updateSymbolicShape(newResultType, targetSymShape));
    rewriter.setInsertionPoint(op);
    SmallVector<Value> dynamicSizes;
    for (size_t i = 0; i < targetSymShape.size(); ++i) {
      if (targetShape[i] != ShapedType::kDynamic) {
        continue;
      }
      Value dimVal = state.getOrCreateDynDimValue(targetSymShape[i], rewriter, loc);
      assert(dimVal && "dynamic axis must have a dim value");
      hoistValueDefBeforeOp(dimVal, op);
      dynamicSizes.push_back(dimVal);
    }
    Value newAlloc = rewriter.create<memref::AllocOp>(loc, newResultType, dynamicSizes, alloc.getSymbolOperands(),
                                                      alloc.getAlignmentAttr());
    state.ssaMap[oldResult] = newAlloc;
    oldResult.replaceAllUsesWith(newAlloc);
    state.toDeleteOps.insert(op);
  }
};

struct ConstantAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<arith::ConstantOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto constantOp = cast<arith::ConstantOp>(op);
    Value cstValue = constantOp.getResult();
    auto rankedType = dyn_cast<MemRefType>(cstValue.getType());
    if (!rankedType) {
      return;
    }
    SmallVector<std::string> symShape;
    for (int64_t i = 0; i < rankedType.getRank(); ++i) {
      symShape.push_back(state.createNewSymbolicDim(rankedType.getDimSize(i)));
    }
    state.updateValueSymbolicShape(cstValue, symShape);
    state.ValuesinFunc.insert(cstValue);
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto constantOp = cast<arith::ConstantOp>(op);
    auto cstValue = constantOp.getResult();
    auto rankedType = dyn_cast<MemRefType>(cstValue.getType());
    if (!rankedType) {
      return;
    }
    Type newType = cstValue.getType();
    auto oldAttr = dyn_cast<DenseElementsAttr>(constantOp.getValue());
    auto newShapedTy = mlir::dyn_cast<ShapedType>(newType);
    if (!newShapedTy) {
      return;
    }
    DenseElementsAttr newAttr = oldAttr.reshape(newShapedTy);
    rewriter.setInsertionPoint(constantOp);
    auto newCstOp = rewriter.create<arith::ConstantOp>(constantOp.getLoc(), newType, newAttr);
    Value newCst = newCstOp.getResult();
    SmallVector<std::string> targetSymShape = state.computeTargetSymShape(newCst);
    SmallVector<int64_t> targetShapeInt = state.getAxesSizes(targetSymShape);
    MemRefType cstShape = dyn_cast<MemRefType>(newCst.getType());
    MemRefType targetShape = MemRefType::get(targetShapeInt, cstShape.getElementType());
    Value finalValue = newCst;
    if (cstShape.getShape() != targetShape.getShape()) {
      Location loc = newCstOp->getLoc();
      rewriter.setInsertionPointAfter(newCstOp);
      auto reshapeOps = state.reshapeValueToSymShape(newCst, targetSymShape, rewriter, loc);
      if (!reshapeOps.empty()) {
        finalValue = reshapeOps.back()->getResult(0);
        state.entryMaterializedOps.insert(reshapeOps.back());
      }
    }
    state.ssaMap[cstValue] = finalValue;
    cstValue.replaceAllUsesWith(finalValue);
    state.toDeleteOps.insert(constantOp);
  }
};

struct ArithOpAdapter final : OpAdapter {
  bool match(Operation *op) const override {
    return (op->getDialect() != nullptr) && op->getDialect()->getNamespace() == "arith" && !isa<arith::ConstantOp>(op);
  }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {}
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    IRMapping mapping;
    bool hasMappedOperand = false;
    for (Value operand : op->getOperands()) {
      if (Value newVal = state.ssaMap.lookup(operand)) {
        mapping.map(operand, newVal);
        hasMappedOperand = true;
      }
    }
    if (!hasMappedOperand) {
      return;
    }
    rewriter.setInsertionPoint(op);
    Operation *newOp = rewriter.clone(*op, mapping);
    for (OpResult oldResult : op->getResults()) {
      Value newResult = newOp->getResult(oldResult.getResultNumber());
      state.ssaMap[oldResult] = newResult;
      oldResult.replaceAllUsesWith(newResult);
    }
    state.toDeleteOps.insert(op);
  }
};

struct AffineApplyAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<affine::AffineApplyOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {}
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    IRMapping mapping;
    bool hasMappedOperand = false;
    for (Value operand : op->getOperands()) {
      if (Value newVal = state.ssaMap.lookup(operand)) {
        mapping.map(operand, newVal);
        hasMappedOperand = true;
      }
    }
    if (!hasMappedOperand) {
      return;
    }
    rewriter.setInsertionPoint(op);
    Operation *newOp = rewriter.clone(*op, mapping);
    for (OpResult oldResult : op->getResults()) {
      Value newResult = newOp->getResult(oldResult.getResultNumber());
      state.ssaMap[oldResult] = newResult;
      oldResult.replaceAllUsesWith(newResult);
    }
    state.toDeleteOps.insert(op);
  }
};

struct StoreOpAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::StoreOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto storeOp = cast<memref::StoreOp>(op);
    Value memref = storeOp.getMemRef();
    Value value = storeOp.getValueToStore();
    auto indices = storeOp.getIndices();
    // Future implementation of extract requires handling multi-dimensional indices
    if (indices.size() != 1) {
      return;
    }
    auto IndexOp = indices[0].getDefiningOp<arith::ConstantOp>();
    auto indAttr = dyn_cast<IntegerAttr>(IndexOp.getValue());
    std::optional<int64_t> idxOpt = indAttr.getValue().getSExtValue();
    if (!idxOpt.has_value()) {
      return;
    }
    state.shapeStoreMap[memref][*idxOpt] = value;
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {}
};

struct DimOpAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::DimOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {}
  void assignLabels(Operation *op, ShapeNormalState &state) const override {
    auto dimOp = cast<memref::DimOp>(op);
    Value source = dimOp.getSource();
    Value indexVal = dimOp.getIndex();
    std::optional<int64_t> idxOpt;
    if (auto cstOp = indexVal.getDefiningOp<arith::ConstantOp>()) {
      if (auto intAttr = dyn_cast<IntegerAttr>(cstOp.getValue())) {
        idxOpt = intAttr.getValue().getSExtValue();
      }
    }
    if (!idxOpt.has_value()) {
      return;
    }
    int64_t idx = *idxOpt;
    SmallVector<std::string> symShape = state.getValueSymbolicShape(source);
    std::string symdim = symShape[idx];
    state.affineMapSymDims[op] = {symdim};
  }
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    if (state.affineMapSymDims[op].empty()) {
      return;
    }
    std::string symdim = state.affineMapSymDims[op][0];
    Location loc = op->getLoc();
    rewriter.setInsertionPoint(op);
    Value newResult = state.getOrCreateDynDimValue(symdim, rewriter, loc);
    if (!newResult) {
      return;
    }
    state.ssaMap[op->getResult(0)] = newResult;
    op->getResult(0).replaceAllUsesWith(newResult);
    state.toDeleteOps.insert(op);
  }
};

struct GlobalAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::GlobalOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto globalOp = cast<memref::GlobalOp>(op);
    auto module = globalOp->getParentOfType<ModuleOp>();
    StringRef symName = globalOp.getSymName();
    module.walk([&symName, &state](memref::GetGlobalOp getGlobal) {
      if (getGlobal.getNameAttr().getLeafReference() != symName) {
        return;
      }
      Value result = getGlobal.getResult();
      auto resultType = dyn_cast<MemRefType>(result.getType());
      if (!resultType) {
        return;
      }
      SmallVector<std::string> symShape;
      for (int64_t i = 0; i < resultType.getRank(); ++i) {
        symShape.push_back(state.createNewSymbolicDim(resultType.getDimSize(i)));
      }
      state.updateValueSymbolicShape(result, symShape);
      state.ValuesinFunc.insert(result);
    });
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto globalOp = cast<memref::GlobalOp>(op);
    auto it = state.globalTargets.find(globalOp.getSymName().str());
    if (it == state.globalTargets.end()) {
      return;
    }
    const GlobalTargetInfo &target = it->second;
    MemRefType oldType = cast<MemRefType>(globalOp.getType());
    MemRefType baseNewType =
      MemRefType::get(target.shape, oldType.getElementType(), oldType.getLayout(), oldType.getMemorySpace());
    MemRefType newMemRefType = cast<MemRefType>(state.manager.updateSymbolicShape(baseNewType, target.symShape));
    if (oldType == newMemRefType) {
      return;
    }
    auto module = globalOp->getParentOfType<ModuleOp>();
    StringRef symName = globalOp.getSymName();
    SmallVector<memref::GetGlobalOp> getGlobalOpsToUpdate;
    module.walk([&symName, &getGlobalOpsToUpdate](memref::GetGlobalOp getGlobal) {
      if (getGlobal.getNameAttr().getLeafReference() == symName) {
        getGlobalOpsToUpdate.push_back(getGlobal);
      }
    });
    Attribute initValue = globalOp.getConstantInitValue();
    if (auto denseAttr = dyn_cast_or_null<DenseElementsAttr>(initValue)) {
      Type newTensorType = memref::getTensorTypeFromMemRefType(newMemRefType);
      initValue = denseAttr.reshape(cast<ShapedType>(newTensorType));
    } else if (globalOp.getConstant()) {
      return;
    }
    SymbolTable symbolTable(module);
    Location loc = globalOp.getLoc();
    rewriter.setInsertionPoint(globalOp);
    StringAttr visibility = globalOp.getSymVisibilityAttr();
    if (!visibility) {
      visibility = rewriter.getStringAttr("private");
    }
    bool isConstant = static_cast<bool>(globalOp.getConstant());
    auto newOp = rewriter.create<memref::GlobalOp>(loc, globalOp.getSymName(), visibility, newMemRefType, initValue,
                                                   isConstant, globalOp.getAlignmentAttr());
    symbolTable.erase(globalOp);
    (void)symbolTable.insert(newOp);
    newOp->moveBefore(&module.front());
    for (memref::GetGlobalOp oldGetGlobal : getGlobalOpsToUpdate) {
      Location getGlobalLoc = oldGetGlobal.getLoc();
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(oldGetGlobal);
      auto newGetGlobal = rewriter.create<memref::GetGlobalOp>(getGlobalLoc, newMemRefType, oldGetGlobal.getNameAttr());
      oldGetGlobal.replaceAllUsesWith(newGetGlobal.getResult());
      oldGetGlobal.erase();
    }
  }
};

static void computeExpandShapeAxes(memref::ExpandShapeOp expandOp, ShapeNormalState &state, ArrayRef<int64_t> indices,
                                   const std::string &srcAxis, SmallVector<std::string> &resultAxes) {
  SmallVector<std::string> childAxes;
  for (int64_t outDim : indices) {
    int64_t dimSize = expandOp.getResultType().getDimSize(outDim);
    std::string newAxis = state.createNewSymbolicDim(dimSize);
    resultAxes[outDim] = newAxis;
    childAxes.push_back(newAxis);
  }
  SmallVector<std::string> childAxesWithoutOne;
  std::copy_if(childAxes.begin(), childAxes.end(), std::back_inserter(childAxesWithoutOne),
               [](const std::string &axis) { return axis != "1"; });
  if (childAxesWithoutOne.size() == 1) {
    auto it = std::find(childAxes.begin(), childAxes.end(), childAxesWithoutOne[0]);
    if (it != childAxes.end()) {
      resultAxes[indices[std::distance(childAxes.begin(), it)]] = srcAxis;
    }
  }
  state.updateDecomposition(srcAxis, childAxes);
}

struct ExpandShapeAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::ExpandShapeOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto expandOp = cast<memref::ExpandShapeOp>(op);
    Value src = expandOp.getSrc();
    Value result = expandOp.getResult();
    SmallVector<std::string> srcSymShape = state.getValueSymbolicShape(src);
    auto reassociationVec = expandOp.getReassociationIndices();
    SmallVector<ArrayRef<int64_t>> reassociation;
    llvm::copy(reassociationVec, std::back_inserter(reassociation));

    int64_t outputRank = expandOp.getResultType().getRank();
    SmallVector<std::string> resultAxes(outputRank);
    for (size_t reassocIdx = 0; reassocIdx < reassociation.size(); ++reassocIdx) {
      const auto &indices = reassociation[reassocIdx];
      std::string srcAxis = srcSymShape[reassocIdx];
      if (indices.size() == 1) {
        int64_t outDim = indices[0];
        if (outDim < outputRank) {
          resultAxes[outDim] = srcAxis;
        }
      } else {
        computeExpandShapeAxes(expandOp, state, indices, srcAxis, resultAxes);
      }
    }
    for (std::string &ax : resultAxes) {
      if (!ax.empty()) {
        auto it = state.axisRenameMap.find(ax);
        if (it != state.axisRenameMap.end()) {
          ax = it->second;
        }
      }
    }
    size_t dynIdx = 0;
    for (size_t outDim = 0; outDim < resultAxes.size(); ++outDim) {
      if (resultAxes[outDim].empty()) {
        resultAxes[outDim] = state.createNewSymbolicDim(expandOp.getResultType().getDimSize(outDim));
      }
      if (expandOp.getResultType().getDimSize(outDim) == ShapedType::kDynamic &&
          state.dynSymtoArgDim.find(resultAxes[outDim]) == state.dynSymtoArgDim.end()) {
        Value dynValue = expandOp.getOutputShape()[dynIdx++];
        if (auto dimOp = dyn_cast<memref::DimOp>(dynValue.getDefiningOp())) {
          auto cstOp = dimOp.getIndex().getDefiningOp<arith::ConstantOp>();
          assert(cstOp && "dim index must be constant");
          int64_t idxVal = cast<IntegerAttr>(cstOp.getValue()).getValue().getSExtValue();
          state.dynSymtoArgDim[resultAxes[outDim]] = std::make_pair(dimOp.getSource(), idxVal);
        } else {
          state.dynSymtoArgDim[resultAxes[outDim]] = std::make_pair(dynValue, static_cast<int64_t>(-1));
        }
      }
    }
    state.updateValueSymbolicShape(result, resultAxes);
    state.ValuesinFunc.insert(result);
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto expandOp = cast<memref::ExpandShapeOp>(op);
    Location loc = op->getLoc();
    Value oldSrc = expandOp.getSrc();
    Value oldResult = expandOp.getResult();
    Value newSrc = state.ssaMap.lookup(oldSrc) ? state.ssaMap.lookup(oldSrc) : oldSrc;
    SmallVector<std::string> newSrcSymShape = state.getValueSymbolicShape(newSrc);
    SmallVector<std::string> targetResultSymShape = state.computeTargetSymShape(oldResult);
    SmallVector<int64_t> targetShapeInt = state.getAxesSizes(targetResultSymShape);
    auto resultShape = dyn_cast<MemRefType>(oldResult.getType());
    if (!resultShape) {
      return;
    }
    Type targetShape = MemRefType::get(targetShapeInt, resultShape.getElementType());
    targetShape = state.manager.updateSymbolicShape(targetShape, targetResultSymShape);
    if (targetResultSymShape == newSrcSymShape) {
      state.ssaMap[oldResult] = newSrc;
      oldResult.replaceAllUsesWith(newSrc);
      state.toDeleteOps.insert(op);
      return;
    }
    auto reshapeOps = state.reshapeValueToSymShape(newSrc, targetResultSymShape, rewriter, loc);
    if (!reshapeOps.empty()) {
      Value result = reshapeOps.back()->getResult(0);
      state.ssaMap[oldResult] = result;
      oldResult.replaceAllUsesWith(result);
      state.toDeleteOps.insert(op);
    }
  }
};

struct CollapseShapeAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::CollapseShapeOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto collapseOp = cast<memref::CollapseShapeOp>(op);
    Value src = collapseOp.getSrc();
    Value result = collapseOp.getResult();
    SmallVector<std::string> srcSymShape = state.getValueSymbolicShape(src);
    auto reassociationVec = collapseOp.getReassociationIndices();
    SmallVector<ArrayRef<int64_t>> reassociation;
    llvm::copy(reassociationVec, std::back_inserter(reassociation));
    SmallVector<std::string> resultSymShape;
    for (auto indices : reassociation) {
      SmallVector<std::string> groupAxes;
      std::transform(indices.begin(), indices.end(), std::back_inserter(groupAxes),
                     [&srcSymShape](int64_t inputDim) { return srcSymShape[inputDim]; });
      if (groupAxes.size() == 1) {
        resultSymShape.push_back(groupAxes[0]);
      } else {
        std::string newAxis = state.getOrCreateSymDimNameAndSize(groupAxes);
        resultSymShape.push_back(newAxis);
        state.updateDecomposition(newAxis, groupAxes);
      }
    }
    state.updateValueSymbolicShape(result, resultSymShape);
    state.ValuesinFunc.insert(result);
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto collapseOp = cast<memref::CollapseShapeOp>(op);
    Location loc = op->getLoc();
    Value oldSrc = collapseOp.getSrc();
    Value oldResult = collapseOp.getResult();
    Value newSrc = state.ssaMap.lookup(oldSrc) ? state.ssaMap.lookup(oldSrc) : oldSrc;
    SmallVector<std::string> newSrcSymShape = state.getValueSymbolicShape(newSrc);
    SmallVector<std::string> targetResultSymShape = state.computeTargetSymShape(oldResult);
    if (targetResultSymShape == newSrcSymShape) {
      state.ssaMap[oldResult] = newSrc;
      oldResult.replaceAllUsesWith(newSrc);
      state.toDeleteOps.insert(op);
      return;
    }
    auto reshapeOps = state.reshapeValueToSymShape(newSrc, targetResultSymShape, rewriter, loc);
    if (!reshapeOps.empty()) {
      Value result = reshapeOps.back()->getResult(0);
      state.ssaMap[oldResult] = result;
      oldResult.replaceAllUsesWith(result);
      state.toDeleteOps.insert(op);
    }
  }
};

struct ReshapeAdapter final : OpAdapter {
  bool match(Operation *op) const override { return isa<memref::ReshapeOp>(op); }

 private:
  static ShapeDimValue getShapeDimValueFromValue(Value v, const ShapeNormalState &state) {
    if (auto cstOp = v.getDefiningOp<arith::ConstantOp>()) {
      return static_cast<int64_t>(cast<IntegerAttr>(cstOp.getValue()).getValue().getSExtValue());
    }
    if (auto dimOp = v.getDefiningOp<memref::DimOp>()) {
      auto idxCstOp = dimOp.getIndex().getDefiningOp<arith::ConstantOp>();
      assert(idxCstOp && "dim index must be constant");
      int64_t dimIdx = cast<IntegerAttr>(idxCstOp.getValue()).getValue().getSExtValue();
      return state.getValueSymbolicShape(dimOp.getSource())[dimIdx];
    }
    return v;
  }
  static SmallVector<ShapeDimValue> computeSrcShapeValues(const SmallVector<std::string> &srcSymShape,
                                                          const ShapeNormalState &state) {
    SmallVector<ShapeDimValue> srcShapeValues;
    for (const auto &i : srcSymShape) {
      auto dynIt = state.dynSymtoArgDim.find(i);
      if (dynIt != state.dynSymtoArgDim.end()) {
        const auto &entry = dynIt->second;
        if (entry.second == -1) {
          if (auto cst = entry.first.getDefiningOp<arith::ConstantOp>()) {
            srcShapeValues.push_back(cast<IntegerAttr>(cst.getValue()).getValue().getSExtValue());
          } else {
            srcShapeValues.push_back(entry.first);
          }
        } else {
          srcShapeValues.push_back(i);
        }
      } else {
        auto axisIt = state.axisSizes.find(i);
        srcShapeValues.push_back(axisIt != state.axisSizes.end() ? axisIt->second : 0);
      }
    }
    return srcShapeValues;
  }
  static void matchDstShapeToSrcShape(const SmallVector<ShapeDimValue> &resultShapeValues,
                                      const SmallVector<ShapeDimValue> &srcShapeValues,
                                      const SmallVector<std::string> &srcSymShape,
                                      SmallVector<std::string> &resultSymShape) {
    size_t resIdx = 0;
    size_t srcIdx = 0;
    while (srcIdx < srcShapeValues.size() && resIdx < resultShapeValues.size()) {
      if (srcShapeValues[srcIdx] == resultShapeValues[resIdx]) {
        resultSymShape[resIdx] = srcSymShape[srcIdx];
        resIdx++;
        srcIdx++;
        continue;
      }
      size_t srcStart = srcIdx;
      int64_t tmpSrcProduct = 1;
      while (srcIdx < srcShapeValues.size() && (std::get_if<int64_t>(&srcShapeValues[srcIdx]) != nullptr)) {
        tmpSrcProduct *= std::get<int64_t>(srcShapeValues[srcIdx]);
        srcIdx++;
      }
      size_t resStart = resIdx;
      int64_t tmpResProduct = 1;
      while (resIdx < resultShapeValues.size() && (std::get_if<int64_t>(&resultShapeValues[resIdx]) != nullptr)) {
        tmpResProduct *= std::get<int64_t>(resultShapeValues[resIdx]);
        resIdx++;
      }
      // support dynamic axis x/2 * 2
      if (tmpSrcProduct != tmpResProduct) {
        break;
      }
      if (srcIdx == srcStart && resIdx == resStart) {
        break;
      }
    }
  }
  static void fillResultSymShape(SmallVector<std::string> &resultSymShape, MemRefType resultType,
                                 const SmallVector<std::pair<int64_t, Value>> &sortedVals, ShapeNormalState &state) {
    for (size_t i = 0; i < resultSymShape.size(); ++i) {
      if (resultSymShape[i].empty()) {
        resultSymShape[i] = state.createNewSymbolicDim(resultType.getShape()[i]);
      }
      if (resultType.getShape()[i] != state.axisSizes[resultSymShape[i]]) {
        resultSymShape[i] = state.createNewSymbolicDim(resultType.getShape()[i]);
      }
      if (resultType.getShape()[i] == ShapedType::kDynamic &&
          state.dynSymtoArgDim.find(resultSymShape[i]) == state.dynSymtoArgDim.end()) {
        Value val = sortedVals[i].second;
        if (auto dimOp = val.getDefiningOp<memref::DimOp>()) {
          auto idxCstOp = dimOp.getIndex().getDefiningOp<arith::ConstantOp>();
          assert(idxCstOp && "dim index must be constant");
          int64_t dimIdx = cast<IntegerAttr>(idxCstOp.getValue()).getValue().getSExtValue();
          state.dynSymtoArgDim[resultSymShape[i]] = std::make_pair(dimOp.getSource(), dimIdx);
        } else if (val) {
          state.dynSymtoArgDim[resultSymShape[i]] = std::make_pair(val, static_cast<int64_t>(-1));
        }
      }
    }
  }

 public:
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto reshapeOp = cast<memref::ReshapeOp>(op);
    Value src = reshapeOp.getSource();
    Value shapeOperand = reshapeOp.getShape();
    Value result = reshapeOp.getResult();
    auto resultType = dyn_cast<MemRefType>(result.getType());
    if (!resultType) {
      return;
    }

    auto &shapeVals = state.shapeStoreMap[shapeOperand];
    SmallVector<std::pair<int64_t, Value>> sortedVals(shapeVals.begin(), shapeVals.end());
    llvm::sort(sortedVals, [](const auto &a, const auto &b) { return a.first < b.first; });
    SmallVector<ShapeDimValue> resultShapeValues;
    for (auto &[idx, val] : sortedVals) {
      (void)idx;
      resultShapeValues.push_back(getShapeDimValueFromValue(val, state));
    }

    SmallVector<std::string> srcSymShape = state.getValueSymbolicShape(src);
    SmallVector<ShapeDimValue> srcShapeValues = computeSrcShapeValues(srcSymShape, state);
    SmallVector<std::string> resultSymShape(resultShapeValues.size());
    matchDstShapeToSrcShape(resultShapeValues, srcShapeValues, srcSymShape, resultSymShape);
    // consider match again from the end

    fillResultSymShape(resultSymShape, resultType, sortedVals, state);
    state.updateValueSymbolicShape(result, resultSymShape);
    state.ValuesinFunc.insert(result);
  }
  void assignLabels(Operation *op, ShapeNormalState &state) const override {}
  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto reshapeOp = cast<memref::ReshapeOp>(op);
    Location loc = op->getLoc();
    Value oldSrc = reshapeOp.getSource();
    Value oldResult = reshapeOp.getResult();
    Value newSrc = state.ssaMap.lookup(oldSrc) ? state.ssaMap.lookup(oldSrc) : oldSrc;
    SmallVector<std::string> newSrcSymShape = state.getValueSymbolicShape(newSrc);
    SmallVector<std::string> targetResultSymShape = state.computeTargetSymShape(oldResult);
    if (targetResultSymShape.empty()) {
      if (state.ssaMap.lookup(oldSrc)) {
        op->setOperand(0, state.ssaMap.lookup(oldSrc));
      }
      return;
    }
    if (targetResultSymShape == newSrcSymShape) {
      state.ssaMap[oldResult] = newSrc;
      oldResult.replaceAllUsesWith(newSrc);
      state.toDeleteOps.insert(op);
      return;
    }
    auto reshapeOps = state.reshapeValueToSymShape(newSrc, targetResultSymShape, rewriter, loc);
    if (!reshapeOps.empty()) {
      Value result = reshapeOps.back()->getResult(0);
      state.ssaMap[oldResult] = result;
      oldResult.replaceAllUsesWith(result);
      state.toDeleteOps.insert(op);
    }
  }
};

struct GenericAdapter final : OpAdapter {
  struct BreakpointData {
    const SmallVector<int64_t> &preLabels;
    SmallVector<bool> &breakpoints;
  };

  struct GenericOperandInfo {
    int64_t numInputs;
    int64_t numOutputs;
  };

  struct GenericNewOperands {
    ArrayRef<Value> newInputs;
    ArrayRef<Value> newInitOperands;
  };

  struct AxisMappingInfo {
    const SmallVector<std::string> &newUnifiedAxesNames;
    const SmallVector<std::pair<int64_t, int64_t>> &duplicateAxisMapping;
  };

  bool match(Operation *op) const override { return isa<linalg::GenericOp>(op); }
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto generic = cast<linalg::GenericOp>(op);
    auto indexingMaps = generic.getIndexingMapsArray();
    auto iteratorTypes = generic.getIteratorTypesArray();
    int64_t numInputs = static_cast<int64_t>(generic.getNumDpsInputs());
    int64_t numOutputs = static_cast<int64_t>(generic.getNumDpsInits());
    int64_t NumLoops = static_cast<int64_t>(iteratorTypes.size());
    SmallVector<std::string> unifiedAxesNames(NumLoops);
    for (int64_t inputIndex = 0; inputIndex < numInputs + numOutputs; ++inputIndex) {
      SmallVector<std::string> SymShape;
      if (inputIndex < numInputs) {
        SymShape = state.getValueSymbolicShape(generic.getDpsInputs()[inputIndex]);
      } else {
        SymShape = state.getValueSymbolicShape(generic.getDpsInits()[inputIndex - numInputs]);
      }
      AffineMap inputIndexingMap = indexingMaps[inputIndex];
      SmallVector<int64_t> inputDimMap;
      for (unsigned i = 0; i < inputIndexingMap.getNumResults(); ++i) {
        if (inputIndexingMap.getResult(i) == 0) {
          inputDimMap.push_back(-1);
          continue;
        }
        auto de = dyn_cast<AffineDimExpr>(inputIndexingMap.getResult(i));
        inputDimMap.push_back(de.getPosition());
      }
      for (size_t i = 0; i < SymShape.size(); ++i) {
        if (inputDimMap[i] == -1) {
          continue;
        }
        if (unifiedAxesNames[inputDimMap[i]].empty()) {
          unifiedAxesNames[inputDimMap[i]] = SymShape[i];
        } else {
          SmallVector<std::string> SymShapeList = {SymShape[i]};
          state.applyRecordedAxisRenames(SymShapeList);
          std::string updatedAxis = state.globalReplaceAxis(SymShapeList[0], unifiedAxesNames[inputDimMap[i]]);
          std::replace_if(
            unifiedAxesNames.begin(), unifiedAxesNames.end(),
            [&SymShapeList, &unifiedAxesNames, &inputDimMap, i](const std::string &affineMapName) {
              return affineMapName == SymShapeList[0] || affineMapName == unifiedAxesNames[inputDimMap[i]];
            },
            updatedAxis);
        }
      }
    }
    for (int64_t outputIndex = 0; outputIndex < numOutputs; ++outputIndex) {
      Value output = generic.getDpsInits()[outputIndex];
      Value result =
        generic.getNumResults() > outputIndex ? generic.getResults()[outputIndex] : generic.getDpsInits()[outputIndex];
      state.updateValueSymbolicShape(result, state.getValueSymbolicShape(output));
      state.ValuesinFunc.insert(result);
    }
    for (auto &unifiedAxesName : unifiedAxesNames) {
      if (unifiedAxesName.empty()) {
        unifiedAxesName = "1";
      }
    }
    state.affineMapSymDims[op] = unifiedAxesNames;
  }

  static bool getOldBreakpoint(size_t pos1, size_t pos2, bool forward, size_t breakpointIdx,
                               const BreakpointData &data) {
    size_t neighborPos = forward ? pos1 + 1 : pos1 - 1;
    bool needBreak = (pos2 != neighborPos);
    if (needBreak) {
      data.breakpoints[breakpointIdx] = true;
    }
    return needBreak;
  }

  static bool updateBreakpoints(const SmallVector<std::string> &symShape,
                                const SmallVector<std::string> &unifiedAxesNames, const SmallVector<int64_t> &preLabels,
                                SmallVector<bool> &breakpoints) {
    bool needAssign = false;
    for (size_t i = 0; i < symShape.size() - 1; ++i) {
      size_t pos1 = std::find(unifiedAxesNames.begin(), unifiedAxesNames.end(), symShape[i]) - unifiedAxesNames.begin();
      size_t pos2 =
        std::find(unifiedAxesNames.begin(), unifiedAxesNames.end(), symShape[i + 1]) - unifiedAxesNames.begin();
      assert(pos1 < unifiedAxesNames.size() && pos2 < unifiedAxesNames.size() && "unsupported generic form");
      if (pos1 < unifiedAxesNames.size() - 1) {
        needAssign |= getOldBreakpoint(pos1, pos2, true, pos1, BreakpointData{preLabels, breakpoints});
      }
    }
    for (size_t i = symShape.size() - 1; i > 0; --i) {
      size_t pos1 = std::find(unifiedAxesNames.begin(), unifiedAxesNames.end(), symShape[i]) - unifiedAxesNames.begin();
      size_t pos2 =
        std::find(unifiedAxesNames.begin(), unifiedAxesNames.end(), symShape[i - 1]) - unifiedAxesNames.begin();
      assert(pos1 < unifiedAxesNames.size() && pos2 < unifiedAxesNames.size() && "unsupported generic form");
      if (pos1 > 0) {
        needAssign |= getOldBreakpoint(pos1, pos2, false, pos1 - 1, BreakpointData{preLabels, breakpoints});
      }
    }
    size_t firstPos =
      std::find(unifiedAxesNames.begin(), unifiedAxesNames.end(), symShape[0]) - unifiedAxesNames.begin();
    if (firstPos != 0) {
      breakpoints[firstPos - 1] = true;
      needAssign = true;
    }
    size_t lastPos =
      std::find(unifiedAxesNames.begin(), unifiedAxesNames.end(), symShape.back()) - unifiedAxesNames.begin();
    if (lastPos != unifiedAxesNames.size() - 1) {
      breakpoints[lastPos] = true;
      needAssign = true;
    }
    return needAssign;
  }

  static void handleGenericIndexOpsForPreservedOne(Operation *op, linalg::GenericOp generic, ShapeNormalState &state,
                                                   const SmallVector<std::string> &oldUnifiedAxesNames,
                                                   const GenericOperandInfo &operandInfo) {
    Block *body = generic.getBody();
    if (body == nullptr) {
      return;
    }
    for (linalg::IndexOp indexOp : body->getOps<linalg::IndexOp>()) {
      int64_t dim = static_cast<int64_t>(indexOp.getDim());
      auto &axesVec = state.unbreakableAxis[indexOp.getOperation()];
      if (oldUnifiedAxesNames[dim] != "1") {
        axesVec.push_back(oldUnifiedAxesNames[dim]);
        continue;
      }

      std::string newAxis = state.createNewSymbolicDim(1, true);
      state.manager.assignLabel(newAxis);
      state.affineMapSymDims[op][dim] = newAxis;
      axesVec.push_back(newAxis);

      for (int64_t inputIndex = 0; inputIndex < operandInfo.numInputs + operandInfo.numOutputs; ++inputIndex) {
        Value preservedOneValue = inputIndex < operandInfo.numInputs
                                    ? generic.getDpsInputs()[inputIndex]
                                    : generic.getDpsInits()[inputIndex - operandInfo.numInputs];
        AffineMap inputIndexingMap = generic.getIndexingMapsArray()[inputIndex];
        for (unsigned i = 0; i < inputIndexingMap.getNumResults(); ++i) {
          if (dyn_cast<AffineDimExpr>(inputIndexingMap.getResult(i)).getPosition() == dim) {
            state.preservedOneValueIndices[op][preservedOneValue][i] = newAxis;
          }
        }
      }
    }
  }

  void assignLabels(Operation *op, ShapeNormalState &state) const override {
    auto generic = cast<linalg::GenericOp>(op);
    int64_t numInputs = static_cast<int64_t>(generic.getNumDpsInputs());
    int64_t numOutputs = static_cast<int64_t>(generic.getNumDpsInits());
    SmallVector<std::string> oldUnifiedAxesNames = state.affineMapSymDims[op];
    SmallVector<std::string> unifiedAxesNames = state.expandGroupedAxes(oldUnifiedAxesNames);
    handleGenericIndexOpsForPreservedOne(op, generic, state, oldUnifiedAxesNames,
                                         GenericOperandInfo{numInputs, numOutputs});
    if (unifiedAxesNames.empty()) {
      if (Block *body = generic.getBody()) {
        for (linalg::IndexOp indexOp : body->getOps<linalg::IndexOp>()) {
          int64_t dim = static_cast<int64_t>(indexOp.getDim());
          state.applyUnbreakableSymDimLabels(oldUnifiedAxesNames[dim]);
        }
      }
      return;
    }
    SmallVector<int64_t> preLabels;
    llvm::transform(unifiedAxesNames, std::back_inserter(preLabels),
                    [&state](const std::string &a) { return state.manager.getLabel(a); });
    SmallVector<bool> breakpoints(unifiedAxesNames.size() - 1, false);
    for (size_t i = 0; i < breakpoints.size(); ++i) {
      breakpoints[i] = (preLabels[i] != preLabels[i + 1]);
    }
    bool needAssignLabel = false;
    for (int64_t ind = 0; ind < numInputs + numOutputs; ++ind) {
      SmallVector<std::string> symShape;
      if (ind < numInputs) {
        symShape = state.expandGroupedAxes(state.getValueSymbolicShape(generic.getDpsInputs()[ind]));
      } else {
        Value outputVal = (generic.getNumResults() > ind - numInputs) ? generic.getResults()[ind - numInputs]
                                                                      : generic.getDpsInits()[ind - numInputs];
        symShape = state.expandGroupedAxes(state.getValueSymbolicShape(outputVal));
      }
      if (symShape.empty()) {
        continue;
      }
      needAssignLabel |= updateBreakpoints(symShape, unifiedAxesNames, preLabels, breakpoints);
    }
    if (!needAssignLabel) {
      return;
    }
    int64_t currentLabel = state.manager.getLabel(unifiedAxesNames[0]);
    for (size_t i = 0; i < breakpoints.size(); ++i) {
      if (breakpoints[i]) {
        currentLabel = state.manager.assignLabel(unifiedAxesNames[i + 1]);
      } else {
        state.manager.assignLabel(unifiedAxesNames[i + 1], currentLabel);
      }
    }

    if (Block *body = generic.getBody()) {
      for (linalg::IndexOp indexOp : body->getOps<linalg::IndexOp>()) {
        int64_t dim = static_cast<int64_t>(indexOp.getDim());
        state.applyUnbreakableSymDimLabels(oldUnifiedAxesNames[dim]);
      }
    }
  }

  static int findAxisIndex(const SmallVector<std::string> &axes, const std::string &a) {
    auto it = std::find(axes.begin(), axes.end(), a);
    return it != axes.end() ? static_cast<int>(it - axes.begin()) : -1;
  }

  static SmallVector<int64_t> getDuplicateAxisTargetIndicesInAffineMap(
    AffineMap oldMap, const SmallVector<std::pair<int64_t, int64_t>> &duplicateAxisMapping) {
    SmallVector<int64_t> indices;
    for (unsigned i = 0; i < oldMap.getNumResults(); ++i) {
      if (oldMap.getResult(i) == 0) {
        continue;
      }
      int64_t oldInd = (int64_t)dyn_cast<AffineDimExpr>(oldMap.getResult(i)).getPosition();
      for (const auto &[oldIdx, targetIdx] : duplicateAxisMapping) {
        if (oldIdx == oldInd) {
          indices.push_back(targetIdx);
        }
      }
    }
    return indices;
  }

  static SmallVector<AffineMap> buildGenericNewIndexingMaps(GenericOp generic, const GenericNewOperands &operands,
                                                            const AxisMappingInfo &axisMapping,
                                                            const ShapeNormalState &state, PatternRewriter &rewriter) {
    llvm::StringMap<int> axisNameCount;
    for (const std::string &axis : axisMapping.newUnifiedAxesNames) {
      axisNameCount[axis]++;
    }
    SmallVector<AffineMap> newIndexingMaps;
    int64_t numInputs = static_cast<int64_t>(generic.getNumDpsInputs());
    int64_t newNumLoops = static_cast<int64_t>(axisMapping.newUnifiedAxesNames.size());
    auto oldIndexingMaps = generic.getIndexingMapsArray();
    for (int64_t ind = 0; ind < numInputs + static_cast<int64_t>(generic.getNumDpsInits()); ++ind) {
      SmallVector<std::string> newSymShape = (ind < numInputs)
                                               ? state.getValueSymbolicShape(operands.newInputs[ind])
                                               : state.getValueSymbolicShape(operands.newInitOperands[ind - numInputs]);
      AffineMap oldMap = oldIndexingMaps[ind];
      SmallVector<int64_t> dupIndices =
        getDuplicateAxisTargetIndicesInAffineMap(oldMap, axisMapping.duplicateAxisMapping);
      SmallVector<AffineExpr> exprsNew(newSymShape.size());
      int64_t dupInd = 0;
      for (size_t k = 0; k < newSymShape.size(); ++k) {
        int64_t pos = (newSymShape[k] == "1") ? 0
                                              : (axisNameCount.lookup(newSymShape[k]) > 1
                                                   ? dupIndices[dupInd++]
                                                   : findAxisIndex(axisMapping.newUnifiedAxesNames, newSymShape[k]));
        exprsNew[k] = rewriter.getAffineDimExpr((unsigned)pos);
      }
      newIndexingMaps.push_back(AffineMap::get(newNumLoops, 0, exprsNew, rewriter.getContext()));
    }
    return newIndexingMaps;
  }

  static SmallVector<utils::IteratorType> buildGenericNewIteratorTypes(
    GenericOp generic, const SmallVector<std::string> &newUnifiedAxesNames,
    const SmallVector<std::string> &affineMapSymDims, const ShapeNormalState &state) {
    SmallVector<int64_t> productionOfUnifiedAxesNames;
    int64_t production = 1;
    int64_t lastValidProduction = -1;
    for (const std::string &axis : affineMapSymDims) {
      if (state.axisSizes.lookup(axis) == ShapedType::kDynamic) {
        productionOfUnifiedAxesNames.push_back(lastValidProduction);
      } else {
        production *= state.axisSizes.lookup(axis);
        productionOfUnifiedAxesNames.push_back(production);
        lastValidProduction = production;
      }
    }
    SmallVector<utils::IteratorType> newIteratorTypes(newUnifiedAxesNames.size(), utils::IteratorType::parallel);
    int64_t accumProduction = 1;
    for (int64_t k = 0; k < static_cast<int64_t>(newUnifiedAxesNames.size()); ++k) {
      std::string axis = newUnifiedAxesNames[k];
      int64_t pos;
      if (state.axisSizes.lookup(axis) == ShapedType::kDynamic) {
        pos = findAxisIndex(affineMapSymDims, axis);
      } else {
        accumProduction *= state.axisSizes.lookup(axis);
        pos =
          std::lower_bound(productionOfUnifiedAxesNames.begin(), productionOfUnifiedAxesNames.end(), accumProduction) -
          productionOfUnifiedAxesNames.begin();
      }
      assert(pos != -1 && "dynamic axis not found");
      newIteratorTypes[k] = generic.getIteratorTypesArray()[pos];
    }
    return newIteratorTypes;
  }

  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    auto generic = cast<linalg::GenericOp>(op);
    Location loc = op->getLoc();
    rewriter.setInsertionPoint(op);

    SmallVector<Value> newInputs;
    llvm::transform(generic.getDpsInputs(), std::back_inserter(newInputs), [&state, &rewriter, op](Value v) {
      return state.ssaMap.lookup(v)
               ? reshapeValuePreservingRecordedUnitAxes(state, rewriter, op, state.ssaMap.lookup(v))
               : reshapeValuePreservingRecordedUnitAxes(state, rewriter, op, v);
    });
    SmallVector<Value> newInitOperands;
    llvm::transform(generic.getDpsInits(), std::back_inserter(newInitOperands), [&state, &rewriter, op](Value v) {
      return state.ssaMap.lookup(v)
               ? reshapeValuePreservingRecordedUnitAxes(state, rewriter, op, state.ssaMap.lookup(v))
               : reshapeValuePreservingRecordedUnitAxes(state, rewriter, op, v);
    });

    auto [newUnifiedAxesNames, duplicateAxisMapping] =
      state.computeTargetSymShapeWithMapping(state.affineMapSymDims[op]);

    if (Block *body = generic.getBody()) {
      int64_t i = 0;
      for (linalg::IndexOp indexOp : body->getOps<linalg::IndexOp>()) {
        std::string symdim = state.unbreakableAxis[indexOp.getOperation()][i++];
        int64_t dim =
          std::find(newUnifiedAxesNames.begin(), newUnifiedAxesNames.end(), symdim) - newUnifiedAxesNames.begin();
        assert(dim != static_cast<int64_t>(newUnifiedAxesNames.size()) && "dim is not in newUnifiedAxesNames");
        indexOp.setDim(dim);
      }
    }
    SmallVector<AffineMap> newIndexingMaps =
      buildGenericNewIndexingMaps(generic, GenericNewOperands{newInputs, newInitOperands},
                                  AxisMappingInfo{newUnifiedAxesNames, duplicateAxisMapping}, state, rewriter);
    SmallVector<utils::IteratorType> newIteratorTypes =
      buildGenericNewIteratorTypes(generic, newUnifiedAxesNames, state.affineMapSymDims[op], state);
    rewriter.setInsertionPoint(op);
    auto newGeneric = rewriter.create<GenericOp>(loc, SmallVector<Type>(), newInputs, newInitOperands, newIndexingMaps,
                                                 newIteratorTypes, nullptr);
    rewriter.cloneRegionBefore(generic.getRegion(), newGeneric.getRegion(), newGeneric.getRegion().begin());
    for (unsigned i = 0; i < generic.getNumDpsInits(); ++i) {
      state.ssaMap[generic.getDpsInits()[i]] = newInitOperands[i];
    }
    state.toDeleteOps.insert(op);
  }
};

static const ShapeNormalState::SubviewAxisTargetExpandRecord *findSubviewAxisExpandPlan(const ShapeNormalState &state,
                                                                                        Operation *op,
                                                                                        int64_t axisIndex) {
  auto it = state.subviewPreExpandPlans.find(op);
  if (it == state.subviewPreExpandPlans.end()) {
    return nullptr;
  }
  auto found = llvm::find_if(it->second, [axisIndex](const auto &rec) { return rec.axisIndex == axisIndex; });
  if (found == it->second.end()) {
    return nullptr;
  }
  return &*found;
}

static ShapeNormalState::SubviewAxisTargetExpandRecord SrcNeedsExpand(Operation *op, ShapeNormalState &state,
                                                                      int64_t axisIndex,
                                                                      SmallVector<std::string> inputFinalAxes,
                                                                      std::string oldResultAxis) {
  auto subviewOp = cast<memref::SubViewOp>(op);
  ShapeNormalState::SubviewAxisTargetExpandRecord rec;
  rec.axisIndex = axisIndex;
  rec.kind = ShapeNormalState::SubviewAxisTargetExpandRecord::Kind::SrcNeedsExpandOnly;

  int64_t size = subviewOp.getStaticSizes()[axisIndex];
  int64_t offset = subviewOp.getStaticOffsets()[axisIndex];
  int64_t stride = subviewOp.getStaticStrides()[axisIndex];
  if (stride != 1 || size == ShapedType::kDynamic) {
    state.isSupported = false;
    return rec;
  }

  int64_t product = 1;
  for (size_t i = 1; i < inputFinalAxes.size(); ++i) {
    const std::string &axis = inputFinalAxes[i];
    product *= state.axisSizes[axis];
  }

  if (state.axisSizes[oldResultAxis] % product != 0 || offset % product != 0) {
    std::string oldInputAxis = state.getValueSymbolicShape(subviewOp.getSource())[axisIndex];
    rec.FinalOffsets.push_back(offset);
    rec.FinalSizes.push_back(size);
    rec.FinalStrides.push_back(stride);
    rec.inputFinalAxes.push_back(oldInputAxis);
    rec.outputFinalAxes.push_back(oldResultAxis);
    return rec;
  }

  SmallVector<std::string> resultDecomposition;
  std::string newAxis = state.createNewSymbolicDim(state.axisSizes[oldResultAxis] / product);

  state.manager.assignLabel(newAxis);
  resultDecomposition.push_back(newAxis);

  for (size_t i = 1; i < inputFinalAxes.size(); ++i) {
    resultDecomposition.push_back(inputFinalAxes[i]);
  }

  for (const auto &i : resultDecomposition) {
    rec.FinalOffsets.push_back(0);
    rec.FinalSizes.push_back(state.axisSizes[i]);
    rec.FinalStrides.push_back(1);
  }
  rec.FinalOffsets[0] = offset / product;

  state.updateDecomposition(oldResultAxis, resultDecomposition);
  state.applyRecordedAxisRenames(inputFinalAxes);
  state.applyRecordedAxisRenames(resultDecomposition);

  rec.inputFinalAxes = std::move(inputFinalAxes);
  rec.outputFinalAxes = std::move(resultDecomposition);
  return rec;
}

static ShapeNormalState::SubviewAxisTargetExpandRecord resultNeedsExpand(Operation *op, ShapeNormalState &state,
                                                                         int64_t axisIndex, std::string oldInputAxis,
                                                                         SmallVector<std::string> outputFinalAxes) {
  auto subviewOp = cast<memref::SubViewOp>(op);
  ShapeNormalState::SubviewAxisTargetExpandRecord rec;
  rec.axisIndex = axisIndex;
  rec.kind = ShapeNormalState::SubviewAxisTargetExpandRecord::Kind::ResultNeedsExpandOnly;

  int64_t size = subviewOp.getStaticSizes()[axisIndex];
  int64_t offset = subviewOp.getStaticOffsets()[axisIndex];
  int64_t stride = subviewOp.getStaticStrides()[axisIndex];
  if (stride != 1 || size == ShapedType::kDynamic) {
    state.isSupported = false;
    return rec;
  }

  int64_t product = 1;
  for (size_t i = 1; i < outputFinalAxes.size(); ++i) {
    const std::string &axis = outputFinalAxes[i];
    product *= state.axisSizes[axis];
  }

  if (state.axisSizes[oldInputAxis] % product != 0 || offset % product != 0) {
    std::string oldResultAxis = state.getValueSymbolicShape(subviewOp.getResult())[axisIndex];
    rec.FinalOffsets.push_back(offset);
    rec.FinalSizes.push_back(size);
    rec.FinalStrides.push_back(stride);
    rec.inputFinalAxes.push_back(oldInputAxis);
    rec.outputFinalAxes.push_back(oldResultAxis);
    return rec;
  }

  SmallVector<std::string> inputDecomposition;
  std::string newAxis = state.createNewSymbolicDim(state.axisSizes[oldInputAxis] / product);
  state.manager.assignLabel(newAxis);
  inputDecomposition.push_back(newAxis);

  for (size_t i = 1; i < outputFinalAxes.size(); ++i) {
    inputDecomposition.push_back(outputFinalAxes[i]);
  }

  for (size_t i = 0; i < inputDecomposition.size(); ++i) {
    rec.FinalOffsets.push_back(0);
    rec.FinalSizes.push_back(state.axisSizes[outputFinalAxes[i]]);
    rec.FinalStrides.push_back(1);
  }

  rec.FinalOffsets[0] = offset / product;

  state.applyRecordedAxisRenames(outputFinalAxes);
  state.applyRecordedAxisRenames(inputDecomposition);

  rec.outputFinalAxes = std::move(outputFinalAxes);
  rec.inputFinalAxes = std::move(inputDecomposition);
  return rec;
}

static void collectExpandShapeOpsAfterAnchor(ModuleOp module, Operation *anchor,
                                             SmallVector<memref::ExpandShapeOp> &out) {
  bool seenAnchor = false;
  module.walk([&anchor, &seenAnchor, &out](Operation *op) {
    if (!seenAnchor) {
      if (op == anchor) {
        seenAnchor = true;
      }
      return;
    }
    if (auto ex = dyn_cast<memref::ExpandShapeOp>(op)) {
      out.push_back(ex);
    }
  });
}

static bool childGroupLabelsUnify(const ShapeNormalState &state, ArrayRef<std::string> children) {
  std::optional<int64_t> label;
  for (const std::string &child : children) {
    if (child.empty() || child == "1") {
      continue;
    }
    int64_t axisLabel = state.manager.getLabel(child);
    if (!label) {
      label = axisLabel;
    } else if (*label != axisLabel) {
      return false;
    }
  }
  return true;
}

// strip ones
static SmallVector<std::string> finestSymAxesAfterModuleExpands(ModuleOp module, const ShapeNormalState &state,
                                                                memref::SubViewOp subviewOp, const std::string &axis) {
  SmallVector<std::string> current;
  current.push_back(axis);
  SmallVector<memref::ExpandShapeOp> expandsAfter;
  collectExpandShapeOpsAfterAnchor(module, subviewOp.getOperation(), expandsAfter);

  for (memref::ExpandShapeOp expandOp : expandsAfter) {
    SmallVector<std::string> inputSymShape = state.getValueSymbolicShape(expandOp.getSrc());
    SmallVector<std::string> outputSymShape = state.getValueSymbolicShape(expandOp.getResult());
    if (inputSymShape.empty() || outputSymShape.empty()) {
      continue;
    }

    auto reassoc = expandOp.getReassociationIndices();
    SmallVector<ArrayRef<int64_t>> reassociation(reassoc.begin(), reassoc.end());

    SmallVector<std::string> next;
    for (const std::string &ax : current) {
      auto inputIt = llvm::find(inputSymShape, ax);
      if (inputIt == inputSymShape.end()) {
        next.push_back(ax);
        continue;
      }
      const auto inputIndex = static_cast<size_t>(std::distance(inputSymShape.begin(), inputIt));
      ArrayRef<int64_t> outputDims = reassociation[inputIndex];
      SmallVector<std::string> children;
      children.reserve(outputDims.size());
      std::transform(outputDims.begin(), outputDims.end(), std::back_inserter(children),
                     [&outputSymShape](int64_t outIdx) { return outputSymShape[static_cast<size_t>(outIdx)]; });

      if (!childGroupLabelsUnify(state, children)) {
        next.append(children);
        continue;
      }
      SmallVector<std::string> nonOne;
      std::copy_if(children.begin(), children.end(), std::back_inserter(nonOne),
                   [](const std::string &child) { return !child.empty() && child != "1"; });
      if (nonOne.size() == 1) {
        next.push_back(nonOne[0]);
      } else {
        next.append(children);
      }
    }
    current = std::move(next);
  }

  if (current.empty()) {
    current.push_back(axis);
  }
  return current;
}

static void analyzeSubviewAxes(ModuleOp module, ShapeNormalState &state) {
  module.walk([&module, &state](memref::SubViewOp subviewOp) {
    Operation *op = subviewOp.getOperation();
    SmallVector<int64_t> updatedAxesIndex = state.updatedAxesIndex[op];
    Value src = subviewOp.getSource();
    Value result = subviewOp.getResult();
    SmallVector<std::string> srcSymShape = state.getValueSymbolicShape(src);
    SmallVector<std::string> resultSymShape = state.getValueSymbolicShape(result);
    for (int64_t axisIndex : updatedAxesIndex) {
      const std::string &srcAxis = srcSymShape[axisIndex];
      const std::string &resultAxis = resultSymShape[axisIndex];
      SmallVector<std::string> srcFinest = finestSymAxesAfterModuleExpands(module, state, subviewOp, srcAxis);
      SmallVector<std::string> resultFinest = finestSymAxesAfterModuleExpands(module, state, subviewOp, resultAxis);
      SmallVector<std::string> srcTarget =
        srcFinest.size() == 1 ? std::move(srcFinest) : state.computeTargetSymShape(srcFinest);
      SmallVector<std::string> resultTarget =
        resultFinest.size() == 1 ? std::move(resultFinest) : state.computeTargetSymShape(resultFinest);
      const bool srcExpand = srcTarget.size() > 1;
      const bool resultExpand = resultTarget.size() > 1;
      if (srcExpand && resultExpand) {
        state.isSupported = false;
        continue;
      }
      if (!srcExpand && !resultExpand) {
        continue;
      }

      if (srcExpand) {
        if (state.axisSizes[srcAxis] == ShapedType::kDynamic) {
          state.isSupported = false;
          return;
        }
        state.subviewPreExpandPlans[op].push_back(
          SrcNeedsExpand(op, state, axisIndex, std::move(srcTarget), resultTarget[0]));
      } else {
        if (state.axisSizes[resultAxis] == ShapedType::kDynamic) {
          state.isSupported = false;
          return;
        }
        state.subviewPreExpandPlans[op].push_back(
          resultNeedsExpand(op, state, axisIndex, srcTarget[0], std::move(resultTarget)));
      }
    }
  });
}

static SmallVector<std::string> computePreSubviewFinalSrcSymShapeFromExpandPlan(
  Operation *op, ShapeNormalState &state, const SmallVector<std::string> &oldSrcSymShape) {
  SmallVector<std::string> out;
  SmallVector<std::string> targetTemp;
  SmallVector<int64_t> updatedAxesIndex = state.updatedAxesIndex[op];
  for (size_t i = 0; i < oldSrcSymShape.size(); ++i) {
    const bool isSubviewAxis = llvm::is_contained(updatedAxesIndex, static_cast<int64_t>(i));
    if (isSubviewAxis) {
      out.append(state.computeTargetSymShape(targetTemp));
      targetTemp.clear();
      if (const auto *rec = findSubviewAxisExpandPlan(state, op, static_cast<int64_t>(i))) {
        out.append(rec->inputFinalAxes);
      } else {
        out.push_back(oldSrcSymShape[i]);
      }
    } else {
      targetTemp.push_back(oldSrcSymShape[i]);
    }
  }
  out.append(state.computeTargetSymShape(targetTemp));
  return out;
}

struct SubviewAdapter final : OpAdapter {
  struct TargetLayoutResult {
    SmallVector<std::string> &targetForSubView;
    SmallVector<std::string> &targetResultSymShape;
    SmallVector<int64_t> &newUpdatedIndex;
    DenseMap<int64_t, int64_t> &newUpdatedIndexToOldTargetIndex;
    int64_t newIndex = 0;
  };

  struct SubviewInputData {
    const SmallVector<std::string> &targetForSubView;
    const SmallVector<int64_t> &targetForSubViewShapeInt;
    const SmallVector<OpFoldResult> &oldOffsets;
    const SmallVector<OpFoldResult> &oldSizes;
    const SmallVector<OpFoldResult> &oldStrides;
    const SmallVector<int64_t> &newUpdatedIndex;
    const DenseMap<int64_t, int64_t> &newUpdatedIndexToOldTargetIndex;
  };

  struct SubviewOutputAttrs {
    SmallVector<OpFoldResult> &offsets;
    SmallVector<OpFoldResult> &sizes;
    SmallVector<OpFoldResult> &strides;
  };

  bool match(Operation *op) const override { return isa<memref::SubViewOp>(op); }

 private:
  static std::string tryGetSymdimFromDynamicSize(OpFoldResult mixedSize, const std::string &srcSymShapeI, Value result,
                                                 size_t i, ShapeNormalState &state) {
    auto getConstInt = [](Value v) -> std::optional<int64_t> {
      if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto a = dyn_cast<IntegerAttr>(c.getValue())) {
          return a.getValue().getSExtValue();
        }
      }
      return std::nullopt;
    };
    if (!mixedSize.is<Value>()) {
      return "";
    }
    auto sizeVal = mixedSize.get<Value>();
    auto it = state.dynSymtoArgDim.find(srcSymShapeI);
    if (it == state.dynSymtoArgDim.end()) {
      return "";
    }
    auto [srcArg, srcIndex] = it->second;
    if (auto dimOp = sizeVal.getDefiningOp<memref::DimOp>()) {
      if (srcIndex < 0) {
        return "";
      }
      std::optional<int64_t> dimIndexOpt;
      if (auto cstOp = dimOp.getIndex().getDefiningOp<arith::ConstantOp>()) {
        if (auto a = dyn_cast<IntegerAttr>(cstOp.getValue())) {
          dimIndexOpt = a.getValue().getSExtValue();
        }
      } else if (auto idxOp = dimOp.getIndex().getDefiningOp<arith::ConstantIndexOp>()) {
        dimIndexOpt = cast<IntegerAttr>(idxOp.getValue()).getValue().getSExtValue();
      }
      if (!dimIndexOpt) {
        return "";
      }
      int64_t dimIndex = *dimIndexOpt;
      SmallVector<std::string> sourceSymShape = state.getValueSymbolicShape(srcArg);
      SmallVector<std::string> sizeSymShape = state.getValueSymbolicShape(dimOp.getSource());
      if (static_cast<size_t>(dimIndex) < sizeSymShape.size() &&
          static_cast<size_t>(srcIndex) < sourceSymShape.size() && sizeSymShape[dimIndex] == sourceSymShape[srcIndex]) {
        return srcSymShapeI;
      }
      return "";
    }
    if (srcIndex == -1) {
      auto sizeConst = getConstInt(sizeVal);
      auto srcConst = getConstInt(srcArg);
      if (sizeConst && srcConst && *sizeConst == *srcConst) {
        return srcSymShapeI;
      }
    }
    return "";
  }

  static void computeSubviewAxisLayout(Operation *op, const ShapeNormalState &state, size_t axisIndex,
                                       const std::string &oldAxis, TargetLayoutResult &result) {
    if (const auto *rec = findSubviewAxisExpandPlan(state, op, static_cast<int64_t>(axisIndex))) {
      for (size_t j = 0; j < rec->outputFinalAxes.size(); ++j) {
        result.newUpdatedIndex.push_back(result.newIndex);
        result.newUpdatedIndexToOldTargetIndex[result.newIndex++] = static_cast<int64_t>(axisIndex);
      }
      result.targetForSubView.append(rec->outputFinalAxes);
    } else {
      result.newUpdatedIndex.push_back(result.newIndex);
      result.newUpdatedIndexToOldTargetIndex[result.newIndex++] = static_cast<int64_t>(axisIndex);
      result.targetForSubView.push_back(oldAxis);
    }
  }

  static void computeTargetLayout(Operation *op, ShapeNormalState &state,
                                  const SmallVector<std::string> &oldResultSymShape,
                                  const SmallVector<int64_t> &updatedAxesIndex, TargetLayoutResult &result) {
    SmallVector<std::string> targetTemp;
    for (size_t i = 0; i < oldResultSymShape.size(); ++i) {
      bool isSubviewAxis = llvm::is_contained(updatedAxesIndex, static_cast<int64_t>(i));
      if (isSubviewAxis) {
        targetTemp = state.computeTargetSymShape(targetTemp);
        result.newIndex += static_cast<int64_t>(targetTemp.size());
        result.targetForSubView.append(state.computeTargetSymShape(targetTemp));
        targetTemp.clear();
        computeSubviewAxisLayout(op, state, i, oldResultSymShape[i], result);
      } else {
        targetTemp.push_back(oldResultSymShape[i]);
      }
    }
    result.targetForSubView.append(state.computeTargetSymShape(targetTemp));
    result.targetResultSymShape = state.computeTargetSymShape(result.targetForSubView);
  }

  static void computeSubviewAttrs(PatternRewriter &rewriter, const ShapeNormalState &state, Operation *op,
                                  const SubviewInputData &inputData, SubviewOutputAttrs &outAttrs) {
    outAttrs.offsets.reserve(inputData.targetForSubView.size());
    outAttrs.sizes.reserve(inputData.targetForSubView.size());
    outAttrs.strides.reserve(inputData.targetForSubView.size());
    size_t i = 0;
    while (i < inputData.targetForSubView.size()) {
      if (!llvm::is_contained(inputData.newUpdatedIndex, static_cast<int64_t>(i))) {
        outAttrs.offsets.push_back(rewriter.getIndexAttr(0));
        outAttrs.sizes.push_back(rewriter.getIndexAttr(inputData.targetForSubViewShapeInt[static_cast<int64_t>(i)]));
        outAttrs.strides.push_back(rewriter.getIndexAttr(1));
        ++i;
      } else {
        auto oldTargetIt = inputData.newUpdatedIndexToOldTargetIndex.find(static_cast<int64_t>(i));
        assert(oldTargetIt != inputData.newUpdatedIndexToOldTargetIndex.end() &&
               "subview updated index must have old-target mapping");
        const int64_t oldTargetIndex = oldTargetIt->second;
        if (const auto *rec = findSubviewAxisExpandPlan(state, op, oldTargetIndex)) {
          llvm::transform(rec->FinalOffsets, std::back_inserter(outAttrs.offsets),
                          [&rewriter](int64_t off) { return rewriter.getIndexAttr(off); });
          llvm::transform(rec->FinalSizes, std::back_inserter(outAttrs.sizes),
                          [&rewriter](int64_t sz) { return rewriter.getIndexAttr(sz); });
          llvm::transform(rec->FinalStrides, std::back_inserter(outAttrs.strides),
                          [&rewriter](int64_t st) { return rewriter.getIndexAttr(st); });
          i += rec->FinalOffsets.size();
        } else {
          outAttrs.offsets.push_back(inputData.oldOffsets[oldTargetIndex]);
          outAttrs.sizes.push_back(inputData.oldSizes[oldTargetIndex]);
          outAttrs.strides.push_back(inputData.oldStrides[oldTargetIndex]);
          ++i;
        }
      }
    }
  }

 public:
  void unifyToFinestAxes(Operation *op, ShapeNormalState &state) const override {
    auto subviewOp = cast<memref::SubViewOp>(op);
    Value src = subviewOp.getSource();
    Value result = subviewOp.getResult();
    ArrayRef<int64_t> offsets = subviewOp.getStaticOffsets();
    ArrayRef<int64_t> sizes = subviewOp.getStaticSizes();
    ArrayRef<int64_t> strides = subviewOp.getStaticStrides();
    SmallVector<std::string> srcSymShape = state.getValueSymbolicShape(src);
    SmallVector<std::string> resultSymShape;
    SmallVector<OpFoldResult> mixedSizes = subviewOp.getMixedSizes();
    for (size_t i = 0; i < srcSymShape.size(); ++i) {
      if (ShapedType::isDynamic(sizes[i])) {
        std::string symdimToUse = tryGetSymdimFromDynamicSize(mixedSizes[i], srcSymShape[i], result, i, state);
        if (symdimToUse.empty()) {
          symdimToUse = state.createNewSymbolicDim(ShapedType::kDynamic);
          state.dynSymtoArgDim[symdimToUse] = std::make_pair(result, static_cast<int64_t>(i));
        }
        resultSymShape.push_back(symdimToUse);
        state.updatedAxesIndex[op].push_back(i);
        continue;
      }
      if (offsets[i] == 0 && strides[i] == 1 && sizes[i] == state.axisSizes[srcSymShape[i]]) {
        resultSymShape.push_back(srcSymShape[i]);
      } else {
        assert(sizes[i] > 0 && "sizes[i] must be greater than 0 in memref.subview op");
        resultSymShape.push_back(state.createNewSymbolicDim(sizes[i]));
        state.updatedAxesIndex[op].push_back(i);
      }
    }
    state.updateValueSymbolicShape(result, resultSymShape);
    state.ValuesinFunc.insert(result);
  }

  static void assignLabelsOnExpandedSymShape(const SmallVector<std::string> &symShape,
                                             const SmallVector<int64_t> &updatedAxesIndex, ShapeNormalState &state) {
    SmallVector<std::string> flat;
    SmallVector<size_t> slotStart(symShape.size(), 0);
    for (size_t s = 0; s < symShape.size(); ++s) {
      slotStart[s] = flat.size();
      flat.append(state.expandAxisRecursively(symShape[s]));
    }
    const size_t n = flat.size();
    if (n == 0) {
      return;
    }

    SmallVector<int64_t> origLabel(n);
    for (size_t i = 0; i < n; ++i) {
      origLabel[i] = state.manager.getLabel(flat[i]);
    }

    SmallVector<char> needBreak(n > 0 ? n - 1 : 0, 0);
    for (size_t i = 0; i + 1 < n; ++i) {
      if (origLabel[i] != origLabel[i + 1]) {
        needBreak[i] = 1;
      }
    }

    for (int64_t axisIndex : updatedAxesIndex) {
      if (axisIndex < 0) {
        continue;
      }
      const auto axisIndexU = static_cast<size_t>(axisIndex);
      if (axisIndexU >= symShape.size()) {
        continue;
      }
      const size_t lo = slotStart[axisIndexU];
      SmallVector<std::string> exp = state.expandAxisRecursively(symShape[axisIndexU]);
      const size_t hi = lo + exp.size();
      if (lo > 0 && lo < n) {
        needBreak[lo - 1] = 1;
      }
      if (hi > 0 && hi < n) {
        needBreak[hi - 1] = 1;
      }
    }

    int64_t currentLabel = state.manager.getLabel(flat[0]);
    if (currentLabel < 0) {
      currentLabel = state.manager.assignLabel(flat[0]);
    }
    for (size_t i = 0; i + 1 < n; ++i) {
      if (needBreak[i] != 0) {
        currentLabel = state.manager.assignLabel(flat[i + 1]);
      } else {
        state.manager.assignLabel(flat[i + 1], currentLabel);
      }
    }
  }

  void assignLabels(Operation *op, ShapeNormalState &state) const override {
    auto subviewOp = cast<memref::SubViewOp>(op);
    Value src = subviewOp.getSource();
    Value result = subviewOp.getResult();
    SmallVector<int64_t> updatedAxesIndex = state.updatedAxesIndex[op];
    SmallVector<std::string> resultSymShape = state.getValueSymbolicShape(result);
    SmallVector<std::string> srcSymShape = state.getValueSymbolicShape(src);
    state.subviewOldSrcSymShape[op] = srcSymShape;

    assignLabelsOnExpandedSymShape(srcSymShape, updatedAxesIndex, state);
    assignLabelsOnExpandedSymShape(resultSymShape, updatedAxesIndex, state);
  }

  void rewrite(Operation *op, ShapeNormalState &state, PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto subviewOp = cast<memref::SubViewOp>(op);
    rewriter.setInsertionPoint(op);
    Value src = subviewOp.getSource();
    Value oldResult = subviewOp.getResult();
    Value newSrc = state.ssaMap.lookup(src) ? state.ssaMap.lookup(src) : src;
    SmallVector<std::string> oldResultSymShape = state.getValueSymbolicShape(oldResult);
    SmallVector<std::string> oldSrcSymShape = state.subviewOldSrcSymShape[op];
    SmallVector<int64_t> updatedAxesIndex = state.updatedAxesIndex[op];
    SmallVector<OpFoldResult> oldOffsets = subviewOp.getMixedOffsets();
    SmallVector<OpFoldResult> oldSizes = subviewOp.getMixedSizes();
    SmallVector<OpFoldResult> oldStrides = subviewOp.getMixedStrides();

    Value finalSrc = newSrc;

    SmallVector<std::string> plannedFinalSrcSym =
      computePreSubviewFinalSrcSymShapeFromExpandPlan(op, state, oldSrcSymShape);
    SmallVector<Operation *> preSubviewReshapeOps =
      state.reshapeValueToSymShape(finalSrc, plannedFinalSrcSym, rewriter, loc);
    if (!preSubviewReshapeOps.empty()) {
      finalSrc = preSubviewReshapeOps.back()->getResult(0);
      state.ValuesinFunc.insert(finalSrc);
    }

    SmallVector<std::string> targetForSubView;
    SmallVector<std::string> targetResultSymShape;
    SmallVector<int64_t> newUpdatedIndex;
    DenseMap<int64_t, int64_t> newUpdatedIndexToOldTargetIndex;
    TargetLayoutResult layoutResult{targetForSubView, targetResultSymShape, newUpdatedIndex,
                                    newUpdatedIndexToOldTargetIndex, 0};
    computeTargetLayout(op, state, oldResultSymShape, updatedAxesIndex, layoutResult);

    SmallVector<int64_t> targetForSubViewShapeInt = state.getAxesSizes(targetForSubView);
    auto srcMemRefTy = cast<MemRefType>(finalSrc.getType());

    SmallVector<OpFoldResult> offsets;
    SmallVector<OpFoldResult> sizes;
    SmallVector<OpFoldResult> strides;
    SubviewInputData subviewInput{targetForSubView, targetForSubViewShapeInt,       oldOffsets, oldSizes, oldStrides,
                                  newUpdatedIndex,  newUpdatedIndexToOldTargetIndex};
    SubviewOutputAttrs subviewOutput{offsets, sizes, strides};
    computeSubviewAttrs(rewriter, state, op, subviewInput, subviewOutput);

    DenseSet<int64_t> dynDimIndicesInTarget;
    for (int64_t i : updatedAxesIndex) {
      if (oldSizes[i].is<Value>()) {
        auto it = std::find(targetForSubView.begin(), targetForSubView.end(), oldResultSymShape[i]);
        assert(it != targetForSubView.end() && "dynamic subview axis should exist in targetForSubView");
        auto pos = static_cast<int64_t>(it - targetForSubView.begin());
        dynDimIndicesInTarget.insert(pos);
      }
    }

    Type inferredResultType = memref::SubViewOp::inferResultType(srcMemRefTy, offsets, sizes, strides);

    Type subviewOutputType = state.manager.updateSymbolicShape(inferredResultType, plannedFinalSrcSym);
    Value subviewResult =
      rewriter.create<memref::SubViewOp>(loc, cast<MemRefType>(subviewOutputType), finalSrc, offsets, sizes, strides);
    Value newResult = state.CastToTargetSymShape(subviewResult, targetForSubView, rewriter, loc);
    for (int64_t dynIndex : dynDimIndicesInTarget) {
      state.dynSymtoArgDim[targetResultSymShape[dynIndex]] = std::make_pair(newResult, dynIndex);
    }
    if (targetForSubView != targetResultSymShape) {
      auto reshapeOps = state.reshapeValueToSymShape(newResult, targetResultSymShape, rewriter, loc);
      if (!reshapeOps.empty()) {
        newResult = reshapeOps.back()->getResult(0);
      }
    }
    state.ssaMap[oldResult] = newResult;
    oldResult.replaceAllUsesWith(newResult);
    state.toDeleteOps.insert(op);
  }
};

static const OpAdapterRegistry &getOpAdapterRegistry() {
  static OpAdapterRegistry R;
  static bool initialized = false;
  if (!initialized) {
    initialized = true;
    R.registerAdapter(std::make_unique<AllocAdapter>());
    R.registerAdapter(std::make_unique<ConstantAdapter>());
    R.registerAdapter(std::make_unique<ArithOpAdapter>());
    R.registerAdapter(std::make_unique<AffineApplyAdapter>());
    R.registerAdapter(std::make_unique<StoreOpAdapter>());
    R.registerAdapter(std::make_unique<DimOpAdapter>());
    R.registerAdapter(std::make_unique<GlobalAdapter>());
    R.registerAdapter(std::make_unique<ExpandShapeAdapter>());
    R.registerAdapter(std::make_unique<CollapseShapeAdapter>());
    R.registerAdapter(std::make_unique<ReshapeAdapter>());
    R.registerAdapter(std::make_unique<GenericAdapter>());
    R.registerAdapter(std::make_unique<SubviewAdapter>());
  }
  return R;
}

void initFinestAxes(func::FuncOp func, ShapeNormalState &state, PatternRewriter &rewriter) {
  for (BlockArgument arg : func.getArguments()) {
    state.ValuesinFunc.insert(arg);
    auto memrefTy = dyn_cast<MemRefType>(arg.getType());
    if (!memrefTy) {
      continue;
    }
    SmallVector<std::string> initialSymbolicShape;
    for (int64_t i = 0; i < memrefTy.getRank(); ++i) {
      int64_t dimSize = memrefTy.getDimSize(i);
      std::string axis = state.createNewSymbolicDim(dimSize);
      if (dimSize == ShapedType::kDynamic) {
        state.dynSymtoArgDim[axis] = std::make_pair(arg, i);
      }
      initialSymbolicShape.push_back(axis);
    }
    state.updateValueSymbolicShape(arg, initialSymbolicShape);
  }
}

void unifyToFinestAxes(ModuleOp module, ShapeNormalState &state) {
  module.walk([&state](Operation *op) {
    if (!state.isSupportedOp(op)) {
      return;
    }
    state.unifyToFinestAxes(op);
  });
}

void collectGlobalTargetShapes(ModuleOp module, ShapeNormalState &state) {
  module.walk([&state](memref::GetGlobalOp getGlobal) {
    Value result = getGlobal.getResult();
    if (!state.ValuesinFunc.contains(result)) {
      return;
    }
    SmallVector<std::string> targetSymShape = state.computeTargetSymShape(result);
    SmallVector<int64_t> targetShape = state.getAxesSizes(targetSymShape);
    StringRef name = getGlobal.getNameAttr().getLeafReference();
    state.globalTargets[name] = {targetSymShape, targetShape};
  });
}

static Value reshapeValuePreservingRecordedUnitAxes(ShapeNormalState &state, PatternRewriter &rewriter, Operation *op,
                                                    Value newValue) {
  auto opIt = state.preservedOneValueIndices.find(op);
  if (opIt == state.preservedOneValueIndices.end()) {
    return newValue;
  }
  const DenseMap<int64_t, std::string> *inner = nullptr;
  Value oldValue;

  for (auto &kv : opIt->second) {
    Value tmpValue = state.ssaMap.lookup(kv.first) ? state.ssaMap[kv.first] : kv.first;
    if (tmpValue == newValue) {
      inner = &kv.second;
      oldValue = kv.first;
      break;
    }
  }
  if ((inner == nullptr) || inner->empty()) {
    return newValue;
  }

  SmallVector<std::string> inputSymShape = state.getValueSymbolicShape(newValue);
  SmallVector<std::string> originSymShape = state.getValueSymbolicShape(oldValue);

  for (auto &kv : *inner) {
    originSymShape[kv.first] = kv.second;
  }
  SmallVector<std::string> targetSymShape = state.computeTargetSymShape(originSymShape);
  if (targetSymShape == inputSymShape) {
    return newValue;
  }

  Location loc = op->getLoc();
  if (Operation *defOp = newValue.getDefiningOp()) {
    rewriter.setInsertionPointAfter(defOp);
    loc = defOp->getLoc();
  } else {
    auto bbArg = dyn_cast<BlockArgument>(newValue);
    if (!bbArg) {
      rewriter.setInsertionPoint(op);
    } else {
      Block *owner = bbArg.getOwner();
      rewriter.setInsertionPointToStart(owner);
    }
  }

  SmallVector<Operation *> ops = state.reshapeValueToSymShape(newValue, targetSymShape, rewriter, loc);
  if (ops.empty()) {
    return newValue;
  }
  return ops.back()->getResult(0);
}

void assignLabels(ModuleOp module, ShapeNormalState &state) {
  state.manager.clearLabels();

  for (auto &axisSize : state.axisSizes) {
    if (axisSize.second == ShapedType::kDynamic) {
      state.manager.assignLabel(axisSize.getKey());
    } else {
      state.manager.assignLabel(axisSize.getKey(), 0);
    }
  }

  module.walk([&state](Operation *op) {
    if (!state.isSupportedOp(op)) {
      return;
    }
    state.assignLabels(op);
  });

  module.walk([&state](func::ReturnOp returnOp) {
    SmallVector<SmallVector<std::string>> shapes;
    llvm::transform(returnOp.getOperands(), std::back_inserter(shapes),
                    [&state](Value v) { return state.getValueSymbolicShape(v); });
    state.returnOpShapes[returnOp] = std::move(shapes);
  });

  for (const auto &entry : state.preservedOneValueIndices) {
    for (const auto &preservedOneValueEntry : entry.second) {
      Value preservedOneValue = preservedOneValueEntry.first;
      SmallVector<std::string> symShape = state.getValueSymbolicShape(preservedOneValue);

      auto assignLabelsOnGroup = [&state](const SmallVector<std::string> &rawSymDims) {
        if (rawSymDims.empty()) {
          return;
        }
        SmallVector<std::string> symDims = state.expandGroupedAxes(rawSymDims);
        if (symDims.size() <= 1) {
          return;
        }
        SmallVector<int64_t> preLabels;
        llvm::transform(symDims, std::back_inserter(preLabels),
                        [&state](const std::string &a) { return state.manager.getLabel(a); });
        SmallVector<bool> breakpoints(symDims.size() - 1, false);
        for (size_t i = 0; i < breakpoints.size(); ++i) {
          breakpoints[i] = (preLabels[i] != preLabels[i + 1]);
        }
        int64_t currentLabel = state.manager.assignLabel(symDims[0]);
        for (size_t i = 0; i < breakpoints.size(); ++i) {
          if (breakpoints[i]) {
            currentLabel = state.manager.assignLabel(symDims[i + 1]);
          } else {
            state.manager.assignLabel(symDims[i + 1], currentLabel);
          }
        }
      };

      SmallVector<std::string> symDimsSegment;
      for (size_t i = 0; i < symShape.size(); ++i) {
        if (preservedOneValueEntry.second.count(i) != 0u) {
          assignLabelsOnGroup(symDimsSegment);
          symDimsSegment.clear();
        } else {
          symDimsSegment.push_back(symShape[i]);
        }
      }
      assignLabelsOnGroup(symDimsSegment);
    }
  }

  for (const auto &entry : state.unbreakableAxis) {
    for (const std::string &sym : entry.second) {
      state.applyUnbreakableSymDimLabels(sym);
    }
  }
}

void solveEntryTargetLayouts(func::FuncOp func, ShapeNormalState &state, PatternRewriter &rewriter) {
  for (int64_t i = static_cast<int64_t>(func.getArguments().size()) - 1; i >= 0; --i) {
    BlockArgument arg = func.getArguments()[i];
    SmallVector<std::string> targetSymShape = state.computeTargetSymShape(arg);
    SmallVector<int64_t> targetShapeInt = state.getAxesSizes(targetSymShape);
    auto shapedTy = dyn_cast<ShapedType>(arg.getType());
    if (!shapedTy) {
      continue;
    }
    if (shapedTy.getShape() == ArrayRef<int64_t>(targetShapeInt)) {
      state.ssaMap[arg] = arg;
      continue;
    }
    Location loc = func.getLoc();
    rewriter.setInsertionPointToStart(&func.getBody().front());
    auto reshapeOps = state.reshapeValueToSymShape(arg, targetSymShape, rewriter, loc);
    if (!reshapeOps.empty()) {
      state.ssaMap[arg] = reshapeOps.back()->getResult(0);
      state.entryMaterializedOps.insert(reshapeOps.back());
    }
  }
}

void rewriteAllOps(ModuleOp module, ShapeNormalState &state, PatternRewriter &rewriter) {
  module.walk([&state, &rewriter](Operation *op) {
    if (state.entryMaterializedOps.contains(op)) {
      return;
    }
    if (!state.isSupportedOp(op)) {
      return;
    }
    state.rewrite(op, rewriter);
  });
}

void materializeReturnReshapes(ModuleOp module, ShapeNormalState &state, PatternRewriter &rewriter) {
  module.walk([&state, &rewriter](func::ReturnOp returnOp) {
    Location loc = returnOp.getLoc();
    SmallVector<Value> newOperands;
    auto func = returnOp->getParentOfType<func::FuncOp>();

    auto it = state.returnOpShapes.find(returnOp);
    if (it == state.returnOpShapes.end()) {
      return;
    }
    const SmallVector<SmallVector<std::string>> &targetSymShapes = it->second;
    for (size_t i = 0; i < returnOp.getNumOperands(); ++i) {
      const SmallVector<std::string> &targetSymShape = targetSymShapes[i];

      Value oldRet = returnOp.getOperand(i);
      Value newRet = state.ssaMap.lookup(oldRet) ? state.ssaMap.lookup(oldRet) : oldRet;
      rewriter.setInsertionPoint(returnOp);
      auto reshapeOps = state.reshapeValueToSymShape(newRet, targetSymShape, rewriter, loc);
      if (!reshapeOps.empty()) {
        newOperands.push_back(reshapeOps.back()->getResult(0));
      } else {
        newOperands.push_back(newRet);
      }
    }

    bool hasChange = false;
    for (size_t i = 0; i < newOperands.size(); ++i) {
      if (newOperands[i] != returnOp.getOperand(i)) {
        hasChange = true;
        break;
      }
    }

    if (hasChange) {
      rewriter.setInsertionPoint(returnOp);
      rewriter.create<func::ReturnOp>(loc, newOperands);
      rewriter.eraseOp(returnOp);
    }

    SmallVector<Type> newResultTypes;
    std::transform(newOperands.begin(), newOperands.end(), std::back_inserter(newResultTypes),
                   [](Value ret) { return ret.getType(); });
    auto newFuncType = FunctionType::get(func.getContext(), func.getFunctionType().getInputs(), newResultTypes);
    func.setFunctionType(newFuncType);
  });
}

static bool analyzeShapeNormalization(ModuleOp module, ShapeNormalState &state, PatternRewriter &rewriter) {
  for (func::FuncOp func : module.getOps<func::FuncOp>()) {
    for (Operation &op : func.getOps()) {
      if (!state.isSupportedOp(&op) && !isa<func::ReturnOp, memref::GetGlobalOp>(op)) {
        return false;
      }
    }
  }
  module.walk([&state, &rewriter](func::FuncOp func) { initFinestAxes(func, state, rewriter); });
  unifyToFinestAxes(module, state);
  for (const auto &decomp : state.decompositions) {
    SmallVector<std::string> expandedAxes = state.expandGroupedAxes(decomp.second);
    state.decompositions[decomp.first()] = expandedAxes;
  }
  state.unifyAxesWithIdenticalDecompositions();
  assignLabels(module, state);
  analyzeSubviewAxes(module, state);
  collectGlobalTargetShapes(module, state);

  if (!state.isSupported) {
    for (const auto &value : state.ValuesinFunc) {
      state.removeValueSymbolicShape(value);
    }
    return false;
  }

  module.walk([](func::FuncOp func) {
    SmallVector<Type> newArgTypes;
    llvm::transform(func.getArguments(), std::back_inserter(newArgTypes),
                    [](BlockArgument arg) { return arg.getType(); });
    auto oldFuncType = func.getFunctionType();
    auto newFuncType = FunctionType::get(func.getContext(), newArgTypes, oldFuncType.getResults());
    func.setFunctionType(newFuncType);
  });
  return true;
}

static void rewriteShapeNormalization(ModuleOp module, ShapeNormalState &state, PatternRewriter &rewriter) {
  module.walk([&state, &rewriter](func::FuncOp func) { solveEntryTargetLayouts(func, state, rewriter); });
  rewriteAllOps(module, state, rewriter);
  materializeReturnReshapes(module, state, rewriter);
  for (Operation *op : state.toDeleteOps) {
    rewriter.eraseOp(op);
  }

  auto isDeadStore = [](memref::StoreOp store) {
    Value memref = store.getMemRef();
    if (isa<BlockArgument>(memref)) {
      return false;
    }
    for (Operation *user : memref.getUsers()) {
      if (!isa<memref::StoreOp>(user)) {
        return false;
      }
    }
    return true;
  };
  auto canErase = [&isDeadStore](Operation *op) {
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      return isDeadStore(store);
    }
    for (Value r : op->getResults()) {
      if (!r.use_empty()) {
        return false;
      }
    }
    return true;
  };
  for (bool changed = true; changed;) {
    changed = false;
    SmallVector<Operation *> ops;
    module.walk([&ops](Operation *op) {
      if (isa<memref::StoreOp, memref::DimOp, memref::AllocOp, arith::ConstantOp>(op)) {
        ops.push_back(op);
      }
    });
    for (Operation *op : llvm::reverse(ops)) {
      if (canErase(op)) {
        rewriter.eraseOp(op);
        changed = true;
      }
    }
  }
}

struct ShapeNormalization : public impl::ShapeNormalizationBase<ShapeNormalization> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    PatternRewriter rewriter(&getContext());

    ShapeNormalState state;
    if (!analyzeShapeNormalization(module, state, rewriter)) {
      return;
    }

    rewriteShapeNormalization(module, state, rewriter);
  }
};

}  // namespace

std::unique_ptr<OperationPass<ModuleOp>> createShapeNormalizationPass() {
  return std::make_unique<ShapeNormalization>();
}
}  // namespace mlir
