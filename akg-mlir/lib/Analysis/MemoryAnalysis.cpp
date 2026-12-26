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

#include "akg/Analysis/MemoryAnalysis.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <array>
#include <tuple>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/AsmState.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/raw_ostream.h"

#include "akg/Utils/AnalysisCommon.hpp"
#include "akg/Utils/AnalysisForNpu.hpp"
#include "akg/Dialect/Affine/Analysis/AffineAnalysis.h"

namespace mlir {

//===----------------------------------------------------------------------===//
// Types (TU-local; public  peak API is declared in MemoryAnalysis.h).
//===----------------------------------------------------------------------===//

constexpr int64_t MULTI_BUFFER_NUM = 2;
constexpr unsigned kInt64BitWidth = 64;
constexpr unsigned kInt1BitWidth = 1;
constexpr int64_t kReduceExtraBufMul = 2;
constexpr int64_t kReduceExtraBufMulXorI = 3;
constexpr double kArgIndexSizeFactor = 1.5;
constexpr size_t kMinDimsForLastAxis = 2;
constexpr int64_t kSecondFromEndOffset = 2;

enum class ReduceOpKind {
  Sum,
  Prod,
  Max,
  Min,
  MaxWithIndexLeft,
  MaxWithIndexRight,
  MinWithIndexLeft,
  MinWithIndexRight,
  Any,
  All,
  XorI,
  OrI,
  AndI,
  None
};

struct BufferInfo {
  int64_t Index;
  bool isScalar = false;
  int64_t totalBufferSize = 0;
  Type elementType;
  llvm::SmallVector<int64_t, kSmallVectorSizeFour> dimLoopIndices;
  // Element-count alignment for each allocation axis; empty outside PTO chains.
  llvm::SmallVector<int64_t, kSmallVectorSizeFour> ptoDimAlignElems;
  int64_t scalarAlignment = 0;
  int64_t broadcastUnit = 0;
  bool propagateAlignAxis = false;
  bool isVirtual = false;
  int64_t OriginOpRecordIndex;
  Value originalValue;
  int64_t allocTime = -1;
  int64_t freeTime = -1;
  int64_t multiNum = 1;
  bool isValid = true;
  bool ignoreInplace = false;
};

// Conditional alias edge (`hasCond=true`): mutually exclusive buffer views (scalar select / scf.if).
struct ConditionalAliasEdge {
  int64_t a;
  int64_t b;
  bool hasCond;
};

// Ordered within an AKG operation: promoted broadcasts, peeled tail body, then
// the original operation. The final coordinate orders its lowered instructions.
using AllocationTime = std::array<int64_t, 4>;
static AllocationTime allocationTime(int64_t op, int64_t instruction = 0) { return {op, 0, 0, instruction}; }
using AllocationId = std::pair<int64_t, unsigned>;  // buffer or workspace, peeled copy

struct VecAllocation {
  int64_t bits = 0;
  AllocationTime definition{}, lastUse{};
  SmallVector<AllocationId, 2> forbiddenAliases;
  AllocationId id{-1, false};
  unsigned stage = 0;  // 0 is shared, 1 and 2 are task-local instances.
  int64_t bitsPerColumn = 0;
  bool exclusive = false;
};

struct VecAllocationPlan {
  SmallVector<VecAllocation> buffers;
  llvm::DenseMap<AllocationId, size_t> indices;

  VecAllocation &root(AllocationId id) {
    auto [it, inserted] = indices.try_emplace(id, buffers.size());
    if (inserted) buffers.push_back({0, {}, {}, {}, id});
    return buffers[it->second];
  }
};

enum class ReductionLayout { Other, Partial, Row };

struct OpRecord {
  ReductionLayout reductionLayout = ReductionLayout::Other;
  int64_t Index;
  int64_t VirtualIndex = -1;
  Operation *sourceOp = nullptr;
  int64_t opTimeIndex = -1;
  SmallVector<int64_t, 1> expandedInputs;
  unsigned ptoXorTempTiles = 0;
  bool selectLiteralTile = false;
  bool scalarSelectScratch = false;
  bool isVirtualOp = false;
  llvm::SmallVector<int64_t> VirtualopIndexes;
  int64_t opType = -1;
  llvm::SmallVector<int64_t> inputBufferIndexes;
  int64_t outputBufferIndex;
  llvm::SmallVector<int64_t, kSmallVectorSizeTwo> extraBufferSizes;
  llvm::SmallVector<int64_t> generatedBufferIndexes;
  llvm::SmallVector<int64_t> killedBufferIndexes;
};

// Union-find over **indices** into external `bufferInfoList_` (no owned `BufferInfo` copies).
class BufferInfoUnionFind {
 public:
  void clear() { parent_.clear(); }

  bool empty() const { return parent_.empty(); }
  size_t size() const { return parent_.size(); }

  void makeSet(int64_t idx) {
    growToBufferCount(idx + 1);
    parent_[idx] = idx;
  }
  // Extend union-find so indices `[0, newCount)` are valid (each new slot is its own root).
  void growToBufferCount(int64_t newCount) {
    while (static_cast<int64_t>(parent_.size()) < newCount) {
      parent_.push_back(static_cast<int64_t>(parent_.size()));
    }
  }

  int64_t find(int64_t idx) const {
    if (parent_[idx] != idx) {
      parent_[idx] = find(parent_[idx]);
    }
    return parent_[idx];
  }
  // The buffer of 'a' is inplace moved into 'b' (therefore 'a' is occurred earlier than 'b' in timeline)
  void unite(int64_t a, int64_t b) { parent_[b] = a; }

  bool sameSet(int64_t a, int64_t b) const { return find(a) == find(b); }

 private:
  mutable llvm::SmallVector<int64_t> parent_;
};

struct InplaceChainSummary {
  int64_t earliestAllocTime = -1;
  int64_t latestFreeTime = -1;
  int64_t maxBufferSizeBits = 0;
  int64_t maxMultiNum = 0;
  int64_t allocatedStartBits = 0;
  int64_t allocatedEndBits = 0;
  bool isTempBuffer = false;
  // Per multibuffer slot address range; each slot is planned independently.
  llvm::SmallVector<std::pair<int64_t, int64_t>, kSmallVectorSizeFour> slotAllocations;
};

struct ChainPlanningEntry {
  int64_t root;
  int64_t slotIndex;
};

struct PlacedChainInstance {
  InplaceChainSummary lifetime;
  int64_t allocatedStartBits = 0;
  int64_t allocatedEndBits = 0;
};

static bool chainLifetimesOverlap(const InplaceChainSummary &a, const InplaceChainSummary &b) {
  if (a.earliestAllocTime < 0 || a.latestFreeTime < 0 || b.earliestAllocTime < 0 || b.latestFreeTime < 0) {
    return true;
  }
  return !(a.latestFreeTime < b.earliestAllocTime || b.latestFreeTime < a.earliestAllocTime);
}

using AddressRanges = llvm::SmallVector<std::pair<int64_t, int64_t>, kSmallVectorSizeEight>;

static int64_t firstFreeOffset(AddressRanges &occupied, int64_t sizeBits, int64_t alignment) {
  llvm::sort(occupied, [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });

  int64_t candidate = 0;
  for (const auto &[start, end] : occupied) {
    if (start - candidate >= sizeBits) {
      return candidate;
    }
    candidate = std::max(candidate, akg::alignUpInt64(end, alignment));
  }
  return candidate;
}

static int64_t findLowestChainAllocationStart(const InplaceChainSummary &cur, int64_t sizeBits,
                                              llvm::ArrayRef<PlacedChainInstance> placed) {
  AddressRanges occupied;
  occupied.reserve(placed.size());
  for (const PlacedChainInstance &instance : placed) {
    if (!chainLifetimesOverlap(cur, instance.lifetime)) {
      continue;
    }
    occupied.emplace_back(instance.allocatedStartBits, instance.allocatedEndBits);
  }
  return firstFreeOffset(occupied, sizeBits, 1);
}

static int64_t chainPeakAllocatedEndBits(const InplaceChainSummary &chain) {
  int64_t peak = chain.allocatedEndBits;
  for (const auto &[start, end] : chain.slotAllocations) {
    (void)start;
    peak = std::max(peak, end);
  }
  return peak;
}

static void accumulateBufferIntoChainSummary(InplaceChainSummary &chain, const BufferInfo &info) {
  if (info.allocTime >= 0) {
    if (chain.earliestAllocTime < 0) {
      chain.earliestAllocTime = info.allocTime;
    } else {
      chain.earliestAllocTime = std::min(chain.earliestAllocTime, info.allocTime);
    }
  }
  if (info.freeTime >= 0) {
    chain.latestFreeTime = std::max(chain.latestFreeTime, info.freeTime);
  }
  chain.maxBufferSizeBits = std::max(chain.maxBufferSizeBits, info.totalBufferSize);
  chain.maxMultiNum = std::max(chain.maxMultiNum, info.multiNum);
}

constexpr int64_t kExtraBufferKeyStride = 64;

static int64_t extraBufferChainKey(int64_t opRecordIndex, unsigned extraSlot) {
  return -((opRecordIndex + 1) * kExtraBufferKeyStride + static_cast<int64_t>(extraSlot) + 1);
}

static std::pair<int64_t, unsigned> decodeExtraBufferChainKey(int64_t chainKey) {
  const int64_t encoded = -chainKey - 1;
  const int64_t opRecordIndex = encoded / kExtraBufferKeyStride - 1;
  const unsigned extraSlot = static_cast<unsigned>(encoded % kExtraBufferKeyStride);
  return {opRecordIndex, extraSlot};
}

static void registerExtraBufferChainSummary(InplaceChainSummary &chain, const OpRecord &opRecord,
                                            int64_t extraBufferSizeBits) {
  chain.isTempBuffer = true;
  chain.earliestAllocTime = opRecord.opTimeIndex;
  chain.latestFreeTime = opRecord.opTimeIndex;
  chain.maxBufferSizeBits = extraBufferSizeBits;
  chain.maxMultiNum = 1;
}

static bool compareChainPlanningEntries(const ChainPlanningEntry &a, const ChainPlanningEntry &b,
                                        const llvm::DenseMap<int64_t, InplaceChainSummary> &summaryMap) {
  const InplaceChainSummary &sa = summaryMap.find(a.root)->second;
  const InplaceChainSummary &sb = summaryMap.find(b.root)->second;
  if (sa.maxMultiNum != sb.maxMultiNum) {
    return sa.maxMultiNum > sb.maxMultiNum;
  }
  if (sa.earliestAllocTime != sb.earliestAllocTime) {
    return sa.earliestAllocTime < sb.earliestAllocTime;
  }
  if (a.root != b.root) {
    return a.root < b.root;
  }
  return a.slotIndex < b.slotIndex;
}

static void placeChainPlanningEntry(const ChainPlanningEntry &planEntry,
                                    llvm::DenseMap<int64_t, InplaceChainSummary> &summaryMap,
                                    llvm::SmallVectorImpl<PlacedChainInstance> &placedInstances) {
  InplaceChainSummary &chainSum = summaryMap[planEntry.root];
  const int64_t sizeBits = chainSum.maxBufferSizeBits;
  const int64_t startBits = findLowestChainAllocationStart(chainSum, sizeBits, placedInstances);
  const int64_t endBits = startBits + sizeBits;

  PlacedChainInstance instance;
  instance.lifetime = chainSum;
  instance.allocatedStartBits = startBits;
  instance.allocatedEndBits = endBits;
  placedInstances.push_back(instance);

  chainSum.slotAllocations.push_back({startBits, endBits});
  if (chainSum.slotAllocations.size() == 1) {
    chainSum.allocatedStartBits = startBits;
    chainSum.allocatedEndBits = endBits;
    return;
  }
  chainSum.allocatedStartBits = std::min(chainSum.allocatedStartBits, startBits);
  chainSum.allocatedEndBits = std::max(chainSum.allocatedEndBits, endBits);
}

//===----------------------------------------------------------------------===//
//  peak estimation pipeline
//===----------------------------------------------------------------------===//

namespace {
constexpr int64_t kOpTypeUnknown = -1;
constexpr int64_t kOpTypeMemRefLoad = 1;
constexpr int64_t kOpTypeMemRefStore = 2;
constexpr int64_t kOpTypeArithNegF = 3;
constexpr int64_t kOpTypeArithElemwise = 4;
constexpr int64_t kOpTypeArithReduce = 5;
constexpr int64_t kOpTypeArithExt = 8;
constexpr int64_t kOpTypeScfIf = 9;
constexpr int64_t kOpTypeArithSelect = 10;
constexpr int64_t kOpTypeScfFor = 11;

struct OperandEquivalenceEntry {
  int64_t bufferIndex = -1;
  Value value;
  // Canonical signature for load index operands; compared instead of `value` when non-empty.
  std::string indexSig;

  bool operator==(const OperandEquivalenceEntry &other) const {
    if (bufferIndex >= 0 || other.bufferIndex >= 0) {
      return bufferIndex >= 0 && other.bufferIndex >= 0 && bufferIndex == other.bufferIndex;
    }
    if (!indexSig.empty() || !other.indexSig.empty()) {
      return !indexSig.empty() && !other.indexSig.empty() && indexSig == other.indexSig;
    }
    return value == other.value;
  }
};

struct EquivalentOpKey {
  Block *materializationScope = nullptr;
  std::pair<int64_t, int64_t> foldedShape{};
  Type foldedResult;
  Operation *enclosingFor = nullptr;
  int64_t opType = kOpTypeUnknown;
  StringRef opName;
  llvm::SmallVector<OperandEquivalenceEntry, kSmallVectorSizeFour> inputOperands;
  DictionaryAttr normalizedAttrs;

  bool operator==(const EquivalentOpKey &other) const {
    if (materializationScope != other.materializationScope || foldedShape != other.foldedShape ||
        foldedResult != other.foldedResult || (foldedResult && opName != other.opName) ||
        enclosingFor != other.enclosingFor || opType != other.opType || normalizedAttrs != other.normalizedAttrs ||
        inputOperands != other.inputOperands) {
      return false;
    }
    if (opType != kOpTypeUnknown) {
      return true;
    }
    return opName == other.opName;
  }
};

struct BrcCstKey {
  Value cst;
  llvm::SmallVector<int64_t, kSmallVectorSizeFour> dimLoopIndices;

  bool operator==(const BrcCstKey &other) const { return cst == other.cst && dimLoopIndices == other.dimLoopIndices; }
};

static std::optional<int64_t> findBrcCstBufferIndex(ArrayRef<std::pair<BrcCstKey, int64_t>> entries,
                                                    const BrcCstKey &key) {
  for (const auto &[entry, bufIdx] : entries) {
    if (entry == key) {
      return bufIdx;
    }
  }
  return std::nullopt;
}

static bool isConstantSsaValue(Value val) {
  Operation *defOp = val.getDefiningOp();
  if (!defOp) {
    return false;
  }
  return isa<arith::ConstantOp, arith::ConstantIndexOp, arith::ConstantIntOp, arith::ConstantFloatOp>(defOp);
}

static Attribute normalizeAttrForEquivalence(Attribute attr, Operation *op,
                                             llvm::function_ref<std::optional<int64_t>(Value)> resolveValueBuffer) {
  if (auto arr = dyn_cast<ArrayAttr>(attr)) {
    llvm::SmallVector<Attribute, kSmallVectorSizeFour> elems;
    elems.reserve(arr.size());
    std::transform(arr.begin(), arr.end(), std::back_inserter(elems), [op, resolveValueBuffer](Attribute elem) {
      return normalizeAttrForEquivalence(elem, op, resolveValueBuffer);
    });
    return ArrayAttr::get(arr.getContext(), elems);
  }
  if (auto dict = dyn_cast<DictionaryAttr>(attr)) {
    llvm::SmallVector<NamedAttribute, kSmallVectorSizeFour> entries;
    entries.reserve(dict.size());
    std::transform(dict.begin(), dict.end(), std::back_inserter(entries), [op, resolveValueBuffer](NamedAttribute na) {
      return NamedAttribute(na.getName(), normalizeAttrForEquivalence(na.getValue(), op, resolveValueBuffer));
    });
    return DictionaryAttr::get(dict.getContext(), entries);
  }
  for (Value operand : op->getOperands()) {
    if (auto constOp = operand.getDefiningOp<arith::ConstantOp>()) {
      if (constOp.getValue() == attr) {
        if (std::optional<int64_t> bufIdx = resolveValueBuffer(operand)) {
          return IntegerAttr::get(IntegerType::get(op->getContext(), kInt64BitWidth), *bufIdx);
        }
      }
    }
  }
  return attr;
}

static DictionaryAttr normalizeOpAttrDictionary(DictionaryAttr attrs, Operation *op,
                                                llvm::function_ref<std::optional<int64_t>(Value)> resolveValueBuffer) {
  llvm::SmallVector<NamedAttribute, kSmallVectorSizeFour> entries;
  entries.reserve(attrs.size());
  std::transform(attrs.begin(), attrs.end(), std::back_inserter(entries), [op, resolveValueBuffer](NamedAttribute na) {
    return NamedAttribute(na.getName(), normalizeAttrForEquivalence(na.getValue(), op, resolveValueBuffer));
  });
  return DictionaryAttr::get(attrs.getContext(), entries);
}

static std::optional<int64_t> findEquivalentOpBufferIndex(ArrayRef<std::pair<EquivalentOpKey, int64_t>> entries,
                                                          const EquivalentOpKey &key) {
  for (const auto &[entry, bufIdx] : entries) {
    if (entry == key) {
      return bufIdx;
    }
  }
  return std::nullopt;
}

static void dumpEquivalentOpKey(llvm::raw_ostream &os, const EquivalentOpKey &key, OpPrintingFlags printFlags) {
  (void)printFlags;
  os << " opType=" << key.opType;
  if (key.opType == kOpTypeUnknown) {
    os << " opName=" << key.opName;
  }
  os << " inputOperands=[";
  for (size_t i = 0; i < key.inputOperands.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    const OperandEquivalenceEntry &entry = key.inputOperands[i];
    if (entry.bufferIndex >= 0) {
      os << "buf:" << entry.bufferIndex;
    } else if (!entry.indexSig.empty()) {
      os << "sig:" << entry.indexSig;
    } else {
      os << "val:";
      entry.value.print(os);
    }
  }
  os << "] attrs=" << key.normalizedAttrs;
}

static void dumpInplaceChainSummaryLine(llvm::raw_ostream &os, const InplaceChainSummary &summary) {
  os << " chainMaxBits=" << summary.maxBufferSizeBits << " chainMultiNum=" << summary.maxMultiNum
     << " isTempBuffer=" << (summary.isTempBuffer ? 1 : 0) << " alloc=[" << summary.earliestAllocTime << ','
     << summary.latestFreeTime << "] addr=[" << summary.allocatedStartBits << ',' << summary.allocatedEndBits << ']';
  if (summary.slotAllocations.empty()) {
    return;
  }
  os << " slots=[";
  for (size_t i = 0; i < summary.slotAllocations.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    os << '[' << summary.slotAllocations[i].first << ',' << summary.slotAllocations[i].second << ']';
  }
  os << ']';
}

static void dumpTempBufferChainLine(llvm::raw_ostream &os, int64_t chainRoot, ArrayRef<OpRecord> perOpList,
                                    OpPrintingFlags printFlags) {
  const auto [opIdx, extraSlot] = decodeExtraBufferChainKey(chainRoot);
  if (opIdx < 0 || opIdx >= static_cast<int64_t>(perOpList.size())) {
    return;
  }
  const OpRecord &opRecord = perOpList[static_cast<size_t>(opIdx)];
  os << "                     extra-buffer[" << extraSlot << "] totalBits=";
  if (extraSlot < opRecord.extraBufferSizes.size()) {
    os << opRecord.extraBufferSizes[extraSlot];
  } else {
    os << '?';
  }
  os << " op:";
  if (opRecord.sourceOp) {
    opRecord.sourceOp->print(os, printFlags);
  } else {
    os << "<unknown>";
  }
  os << '\n';
}

static void dumpChainBufferLine(llvm::raw_ostream &os, int64_t bufIdx, const BufferInfo &info,
                                ArrayRef<OpRecord> perOpList, OpPrintingFlags printFlags) {
  os << "              buffer[" << bufIdx << "] totalBits=" << info.totalBufferSize;
  if (info.multiNum > 1) {
    os << " multiNum=" << info.multiNum;
  }
  os << " op:";
  Operation *originOp = nullptr;
  if (info.OriginOpRecordIndex >= 0 && info.OriginOpRecordIndex < static_cast<int64_t>(perOpList.size())) {
    originOp = perOpList[static_cast<size_t>(info.OriginOpRecordIndex)].sourceOp;
  }
  if (originOp) {
    originOp->print(os, printFlags);
  } else if (info.originalValue) {
    os << '<';
    info.originalValue.print(os);
    os << '>';
  } else {
    os << "<unknown>";
  }
  os << '\n';
}

static void dumpInt64IndexList(llvm::raw_ostream &os, ArrayRef<int64_t> values) {
  os << '[';
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    os << values[i];
  }
  os << ']';
}

static void dumpBufferIndexSummary(llvm::raw_ostream &os, int64_t bufIdx, ArrayRef<BufferInfo> bufferList) {
  os << bufIdx;
  if (bufIdx < 0 || bufIdx >= static_cast<int64_t>(bufferList.size())) {
    return;
  }
  const BufferInfo &info = bufferList[static_cast<size_t>(bufIdx)];
  os << "{bits=" << info.totalBufferSize << " scalar=" << (info.isScalar ? 1 : 0) << " valid=" << (info.isValid ? 1 : 0)
     << " virtual=" << (info.isVirtual ? 1 : 0) << " multiNum=" << info.multiNum << " alloc=" << info.allocTime
     << " free=" << info.freeTime << " originOpRec=" << info.OriginOpRecordIndex << " dimLoops=";
  dumpInt64IndexList(os, info.dimLoopIndices);
  if (!info.ptoDimAlignElems.empty()) {
    os << " ptoDimAlignElems=";
    dumpInt64IndexList(os, info.ptoDimAlignElems);
  }
  os << '}';
}

static void dumpBufferIndexListSummary(llvm::raw_ostream &os, ArrayRef<int64_t> bufIdxs,
                                       ArrayRef<BufferInfo> bufferList) {
  os << '[';
  for (size_t i = 0; i < bufIdxs.size(); ++i) {
    if (i > 0) {
      os << ',';
    }
    dumpBufferIndexSummary(os, bufIdxs[i], bufferList);
  }
  os << ']';
}

static void dumpOpRecordLine(llvm::raw_ostream &os, const OpRecord &rec, ArrayRef<BufferInfo> bufferList,
                             OpPrintingFlags printFlags) {
  os << "       opRecord[" << rec.Index << "] opType=" << rec.opType << " opTime=" << rec.opTimeIndex
     << " isVirtual=" << (rec.isVirtualOp ? 1 : 0) << " virtualIndex=" << rec.VirtualIndex << " virtualOpIndexes=";
  dumpInt64IndexList(os, rec.VirtualopIndexes);
  os << " extraBufferSizes=";
  dumpInt64IndexList(os, rec.extraBufferSizes);
  os << " op:";
  if (rec.sourceOp) {
    rec.sourceOp->print(os, printFlags);
  } else {
    os << "<unknown>";
  }
  os << '\n';
  os << "         inputBuffers=";
  dumpBufferIndexListSummary(os, rec.inputBufferIndexes, bufferList);
  os << " outputBuffer=";
  dumpBufferIndexSummary(os, rec.outputBufferIndex, bufferList);
  os << " generated=";
  dumpBufferIndexListSummary(os, rec.generatedBufferIndexes, bufferList);
  os << " killed=";
  dumpBufferIndexListSummary(os, rec.killedBufferIndexes, bufferList);
  os << '\n';
}

static void dumpOpRecordsSection(llvm::raw_ostream &os, ArrayRef<OpRecord> perOpList, ArrayRef<BufferInfo> bufferList,
                                 OpPrintingFlags printFlags) {
  llvm::SmallVector<const OpRecord *, kSmallVectorSizeZero> records;
  records.reserve(perOpList.size());
  for (const OpRecord &rec : perOpList) {
    if (rec.opType == kOpTypeScfFor) {
      continue;
    }
    if (rec.sourceOp && isa<scf::ForOp>(rec.sourceOp)) {
      continue;
    }
    records.push_back(&rec);
  }

  os << "     op-records(excl-for) count=" << records.size() << '\n';
  for (const OpRecord *rec : records) {
    dumpOpRecordLine(os, *rec, bufferList, printFlags);
  }
}

static void dumpEquivalentOpDedupSection(llvm::raw_ostream &os, ArrayRef<std::pair<EquivalentOpKey, int64_t>> entries,
                                         ArrayRef<BufferInfo> bufferList, OpPrintingFlags printFlags) {
  if (entries.empty()) {
    return;
  }
  os << "     equivalent-op-dedup entries=" << entries.size() << '\n';
  for (const auto &[key, bufIdx] : entries) {
    os << "       bufferIdx=" << bufIdx;
    if (bufIdx >= 0 && bufIdx < static_cast<int64_t>(bufferList.size())) {
      const BufferInfo &info = bufferList[static_cast<size_t>(bufIdx)];
      os << " lifetime=[" << info.allocTime << ',' << info.freeTime << ']';
    }
    os << ' ';
    dumpEquivalentOpKey(os, key, printFlags);
    os << '\n';
  }
}
}  // namespace

struct LoadAlignAxisResolution {
  bool appendAlignAxis = false;
  int64_t alignAxisElems = 1;
  bool propagateAlignAxis = false;
};

struct LoopTileBounds {
  int64_t width;
  int64_t mainIterations;
  int64_t tail;
  bool coversWholeLoop() const { return width > 1 && mainIterations == 1 && !tail; }
};

static LoopTileBounds computeLoopTile(scf::ForOp loop, int64_t width, int64_t outerWidth = 0) {
  auto lower = getConstantIntValue(loop.getLowerBound());
  auto upper = getConstantIntValue(loop.getUpperBound());
  auto step = getConstantIntValue(loop.getStep());
  if (!lower || !upper || !step || *step <= 0 || *upper <= *lower || width <= 1) return {width, -1, 0};
  int64_t count = akg::ceilDivInt64(*upper - *lower, *step);
  int64_t tail = count > width ? count % width : 0;
  if (outerWidth > 0 && outerWidth < count) {
    // Inner tiles restart at each outer block. Size the tail allocation for
    // both a full outer block and the final, possibly shorter, outer block.
    tail = std::max(outerWidth % width, (count % outerWidth) % width);
  }
  return {width, count / width, tail};
}

class MemoryPeakEstimator {
 public:
  explicit MemoryPeakEstimator(PeakAnalysisInput input);

  void run(PeakAnalysisResult &out, PeakAnalysisCache *cache = nullptr);

  void dumpInplaceChains(llvm::raw_ostream &os) const;
  bool hasInlineBroadcastLoopDims(Operation *op) const { return hasMismatchedInputDims(op, false); }
  bool hasInlineTransposeLoopDims(Operation *op) const { return hasMismatchedInputDims(op, true); }
  bool isMaterializedCstBufferIndex(int64_t bufIdx) const;
  int64_t findMaterializedCstBufferIndex(Value cst, ArrayRef<int64_t> dimLoopIndices) const;
  int64_t totalBitsfromBuffer(const BufferInfo &info) const;

 private:
  PeakAnalysisInput input_;
  llvm::DenseSet<Operation *> hoistedOps_;
  // Hoists that depend on the dispatch IV live before the serial loops,
  // but still inside each pipeline stage.
  llvm::SetVector<Operation *> taskHoists_;
  int64_t pipelineEntry_ = 0;
  VecAllocationPlan allocationPlan_;
  using BroadcastKey = std::tuple<Block *, int64_t, int64_t, int64_t>;
  llvm::DenseMap<BroadcastKey, size_t> broadcastExpansions_;
  bool hasHoistedLiteral_ = false;
  bool mixedBroadcastUnits_ = false;
  llvm::DenseMap<Operation *, int64_t> hoistedCounts_;
  llvm::DenseMap<std::pair<Type, int64_t>, size_t> sumSeeds_;
  llvm::DenseMap<int64_t, scf::ForOp> rowReductions_;
  llvm::DenseMap<scf::ForOp, int64_t> loopEntries_;
  void setMaterializationScope(EquivalentOpKey &key, Operation *op, scf::ForOp loop);
  void recordExpansion(BroadcastKey key, AllocationTime use, scf::ForOp hoist, int64_t bitsPerColumn);
  scf::ForOp broadcastHoistLoop(scf::ForOp loop, Value source) const;
  void seedVecAlignments(SmallVectorImpl<int64_t> &worklist);
  void connectPaddingOperands(OpRecord &rec, SmallVectorImpl<SmallVector<int64_t>> &edges,
                              SmallVectorImpl<int64_t> &worklist);
  void recordScalarSelectBuffers(const OpRecord &rec);
  void recordAllocationConstraints(const OpRecord &rec, llvm::DenseMap<int64_t, bool> &literalNeedsTile);
  void recordOpScratch(const OpRecord &rec);
  bool hasMismatchedInputDims(Operation *op, bool transpose) const;
  bool canHoistAfterVectorization(Operation *op, llvm::DenseMap<Value, bool> &invariant);
  void collectHoistedOps_();
  void scheduleHoistedOps(int64_t &opTimeIndex);
  void scheduleTaskHoists(int64_t &opTimeIndex);
  void extendLoopInvariantLifetimes_(int64_t lastOpTime);
  // One vector covers the columns in a block, but the serial row loop survives.
  bool isBlockVectorAxis(scf::ForOp loop) const {
    if (!input_.enablePto || !input_.planVecAllocations || input_.taskPipelineRoot) return false;
    auto parent = dyn_cast<scf::ForOp>(loop->getParentOp());
    if (!parent || input_.outerTileSizePerLoop.lookup(parent) <= 1 || input_.tileUpperBoundPerLoop.lookup(parent) > 1 ||
        loop.getNumRegionIterArgs()) {
      return false;
    }
    const auto tile = getLoopTile(loop);
    return tile.mainIterations > 1 && !tile.tail && tile.width == input_.outerTileSizePerLoop.lookup(loop);
  }
  bool foldsLoopForHoist(scf::ForOp loop) const { return foldsReductionLoop(loop) || isBlockVectorAxis(loop); }
  bool retainsLoop(scf::ForOp loop) const {
    return !input_.unitParallelLoops.contains(loop) &&
           !(input_.isWholeTiledLoop.lookup(loop) && input_.tileUpperBoundPerLoop.lookup(loop) > 1);
  }

  llvm::SmallVector<scf::ForOp, kSmallVectorSizeEight> orderedForOps_;
  llvm::DenseMap<scf::ForOp, int64_t> forOpToIndex_;

  llvm::SmallVector<OpRecord, kSmallVectorSizeZero> perOpList_;
  llvm::SmallVector<BufferInfo> bufferInfoList_;

  llvm::DenseMap<Operation *, int64_t> perOpIndexMap_;
  llvm::DenseMap<Value, int64_t> bufferInfoIndexMap_;
  llvm::SmallVector<std::pair<EquivalentOpKey, int64_t>, kSmallVectorSizeSixteen> equivalentOpBufferMap_;
  llvm::SmallVector<std::pair<BrcCstKey, int64_t>, kSmallVectorSizeSixteen> brcCstBufferMap_;

  SmallVector<int64_t, kSmallVectorSizeFour> TimelineOpIndexList;

  BufferInfoUnionFind bufferInfoUnionFind_;

  // Per inplace-chain stats keyed by union-find root buffer index.
  llvm::DenseMap<int64_t, InplaceChainSummary> inplaceChainSummary_;

  llvm::SmallVector<ConditionalAliasEdge, kSmallVectorSizeEight> conditionalAliasEdges_;

  bool canReuseTimeline(const PeakAnalysisInput &prior) const;
  int64_t prepareTimeline(PeakAnalysisCache *cache);
  int64_t lastTime_ = 0;
  SmallVector<std::pair<int64_t, int64_t>> inlineBroadcasts_;
  void modelInlineBroadcast(OpRecord &rec, const BufferInfo &output);
  void initPerOp_();
  OpRecord &createBaseOpRecord_(Operation *op);
  void initPerOpForForOp_(scf::ForOp forOp);
  void initPerOpForIfOp_(scf::IfOp ifOp);
  void resolveLiteralInputs(OpRecord &rec, Operation *op, llvm::MutableArrayRef<int64_t> orderedInputBuffers);
  int64_t lookupOrRegisterEquivalentOp(Operation *op, ArrayRef<int64_t> inputs);
  void initPerOpForGenericOp_(Operation *op);
  void initReduceOps_(int64_t recIndex, int64_t bufferIndex, Operation *op);
  void InferOutputBufferShape_(BufferInfo &outputBufferInfo, Operation *op, OpRecord &rec,
                               bool recordInlineBroadcastExtraBuffer = true);
  LoadAlignAxisResolution resolveLoadAppendAlignAxis_(memref::LoadOp loadOp, ArrayRef<int64_t> rawDimLoopIndices,
                                                      Type elemTy) const;
  void inferShapeFromInput_(ArrayRef<int64_t> inputBufferIndexes, BufferInfo &outputBufferInfo, OpRecord &rec,
                            Operation *op, bool recordInlineBroadcastExtraBuffer = true);
  void buildForOpWalkOrder_();
  void normalizeTileBounds();
  void assignBlockInputBufferAllocTime_(scf::ForOp forOp, int64_t opTimeIndex);
  void DimLoopIndicesToShape(ArrayRef<int64_t> dimLoopIndices, SmallVectorImpl<int64_t> &outBounds) const;
  void inferEnclosingDimLoopIndices_(Operation *op, SmallVectorImpl<int64_t> &outIndices) const;
  void inferDimLoopIndicesFromForOps_(ArrayRef<scf::ForOp> loops, SmallVectorImpl<int64_t> &outIndices) const;
  void inferIterArgDimLoopIndices_(scf::ForOp owningFor, SmallVectorImpl<int64_t> &outIndices) const;
  static bool isScfRegionIterArgBuffer_(const BufferInfo &info);
  int64_t resolveOperandBufferIndex_(Value input, Operation *op);
  int64_t getOrCreateBlockInputBufferIndex_(Value input, const OpRecord &rec, Operation *op);
  int64_t getOrCreateBrcCstBuffer_(Value cst, ArrayRef<int64_t> dimLoopIndices, OpRecord &rec, Operation *op);
  EquivalentOpKey buildEquivalentOpKeyFromRecord_(Operation *op, Operation *enclosingFor,
                                                  ArrayRef<int64_t> orderedInputBufferIndexes);
  void analyzeConditionalControlFlow_();
  void assignForEntryTimeline_(scf::ForOp forOp, int64_t &opTimeIndex);
  void assignForExitTimeline_(Operation *op, int64_t &opTimeIndex);
  void assignInputBufferFreeTime_(const OpRecord &opRecord, int64_t opTimeIndex);
  void assignIterArgFreeTimeAtForExit_(scf::ForOp forOp, int64_t opTimeIndex, OpRecord &forOpRecord);
  void assignOpTimeline_(Operation *op, int64_t &opTimeIndex);
  void assignGenBuffersAllocTime_(OpRecord &opRecord, int64_t opTimeIndex);
  void assignVirtualOpTimeline_(const OpRecord &opRecord, int64_t &opTimeIndex);

  int64_t buildBufferTimeline();
  void modelReductionBuffer(OpRecord &rec);
  void propagatePtoDimPadding();
  void markPtoReductionPadding(const OpRecord &rec, SmallVectorImpl<int64_t> &worklist);
  void markPtoTransposePadding(const OpRecord &rec, SmallVectorImpl<int64_t> &worklist);
  void modelSelectBuffer(OpRecord &rec, arith::SelectOp select);
  void modelLoadBuffer(OpRecord &rec, BufferInfo &output);
  void modelOperationBuffers();
  void modelStoreAndBroadcastBuffers();
  bool recordSingletonBroadcastBuffers(OpRecord &consumer, int64_t sourceIndex, ArrayRef<int64_t> axes,
                                       llvm::DenseMap<Value, int64_t> &alignments);
  void recordArithmeticBroadcasts(OpRecord &rec, llvm::DenseMap<Value, int64_t> &alignments);
  scf::ForOp findEnclosingAxisLoop(Operation *op, int64_t axis, scf::ForOp fallback = {}) const;
  LoopTileBounds getLoopTile(scf::ForOp loop) const;
  bool foldsReductionLoop(scf::ForOp loop) const {
    return loop && loop.getNumRegionIterArgs() && getLoopTile(loop).mainIterations == 1;
  }
  int64_t loopExitTime(scf::ForOp loop) const { return perOpList_[perOpIndexMap_.lookup(loop)].opTimeIndex; }
  bool hasStablePipelineWidths() const;
  void collectPipelineBound(PeakAnalysisResult &out) const;
  int64_t planVecAllocations(PeakAnalysisResult &out);
  void expandTaskPipelineAllocations();
  void recordVecBuffer(const BufferInfo &info);
  void computeBufferLifetimes(int64_t lastOpTime);
  void recordRowReductionBuffers(const OpRecord &rec, scf::ForOp loop);
  void recordReductionSeed(scf::ForOp loop, BlockArgument arg, const BufferInfo &info, int64_t entry);
  void recordHoistedLiteral(ArrayRef<const OpRecord *> uses, BufferInfo &info);
  void invalidateFullyInlinedBrcCstBuffers_();

  int64_t scaledBufferBitsForStoreBroadcastChain_(const BufferInfo &info) const;
  void replaceExtraBufferSizesMatching_(int64_t oldSize, int64_t newSize);
  void propagateStoreBroadcastInputChainResize_(int64_t startBufIdx);

  void analyzeIntraOpInplace();
  void analyzeInterOpInplace();
  int64_t computePeakBits();

  // Innermost enclosing `scf.for` for `op`, skipping reduce-x loops outward.
  Operation *innermostEnclosingScfFor(Operation *op);
};

//=================== extra buffer size calculation ===================
namespace {
constexpr int kVectorBlockSizeBit = 256;
constexpr unsigned kIntrBytesPerBlock = 32;
constexpr unsigned kIntrBytesPerRepeat = 256;
constexpr unsigned kArgIndexBitWidth = 32;
// Mirrors util::srcNumPerRepeatOfVBRCBIntrin in HIVM GetExtraBuffers.
constexpr int64_t kSrcNumPerRepeatOfVBRCBIntrin = 8;

inline int64_t ceilFactor(int64_t x, int64_t y) { return (x + y - 1) / y * y; }

int64_t getNumPerBlockTy(Type t) {
  const unsigned bw = getElementTypeOrSelf(t).getIntOrFloatBitWidth();
  return static_cast<int64_t>(kIntrBytesPerBlock / (bw / kBitsPerByte));
}

int64_t getNumPerRepeatTy(Type t) {
  const unsigned bw = getElementTypeOrSelf(t).getIntOrFloatBitWidth();
  return static_cast<int64_t>(kIntrBytesPerRepeat / (bw / kBitsPerByte));
}

bool isArgminOrArgmaxKind(ReduceOpKind op) {
  return op == ReduceOpKind::MaxWithIndexLeft || op == ReduceOpKind::MaxWithIndexRight ||
         op == ReduceOpKind::MinWithIndexLeft || op == ReduceOpKind::MinWithIndexRight;
}

// Extra scratch element count for **last-dim** reduce (HIVM vector rules). Returns 0 if none.
static int64_t refineReduceExtraBufferSizeDynamic(ShapedType srcType, int64_t srcAllocTotalSize, int64_t reductionDim,
                                                  ReduceOpKind arithOp) {
  Type eleType = srcType.getElementType();
  if (eleType.isInteger() && (reductionDim == srcType.getRank() - 1)) {
    return arithOp == ReduceOpKind::XorI ? kReduceExtraBufMulXorI * srcAllocTotalSize
                                         : kReduceExtraBufMul * srcAllocTotalSize;
  }
  return srcAllocTotalSize;
}

struct ReduceExtraBufferParams {
  ShapedType srcType;
  int64_t srcAllocTotalSize;
  int64_t reductionDim;
  int64_t rDim;
  int64_t aDim;
  int numPerBlock;
  int numPerRepeat;
  ReduceOpKind arithOp;
};

static int64_t refineReduceExtraBufferSizeInteger(const ReduceExtraBufferParams &params) {
  if (params.rDim > params.numPerRepeat) {
    if (params.arithOp == ReduceOpKind::XorI) {
      return params.aDim * params.numPerRepeat * kReduceExtraBufMul + params.aDim * params.numPerBlock;
    }
    return params.aDim * params.numPerRepeat + params.aDim * params.numPerBlock;
  }
  return params.arithOp == ReduceOpKind::XorI ? kReduceExtraBufMulXorI * params.srcAllocTotalSize
                                              : kReduceExtraBufMul * params.srcAllocTotalSize;
}

static int64_t refineReduceExtraBufferSizeFloat(const ReduceExtraBufferParams &params) {
  if ((params.arithOp == ReduceOpKind::Max || params.arithOp == ReduceOpKind::Min) && params.reductionDim == 0 &&
      params.srcType.getRank() == 1) {
    return params.rDim <= params.numPerRepeat ? 0 : params.numPerRepeat;
  }
  if (params.rDim < params.numPerBlock) {
    return params.rDim % kReduceExtraBufMul == 0 ? params.srcAllocTotalSize / kReduceExtraBufMul : 0;
  }
  if (params.rDim >= params.numPerBlock && params.rDim <= params.numPerRepeat) {
    return 0;
  }
  if (params.rDim > params.numPerRepeat && params.rDim <= params.numPerRepeat * kReduceExtraBufMul) {
    return params.aDim * params.numPerRepeat;
  }
  if (params.rDim > params.numPerRepeat * kReduceExtraBufMul) {
    return params.srcAllocTotalSize / kReduceExtraBufMul;
  }
  return 0;
}

static bool isIntegerLikeReduceOp(ReduceOpKind arithOp, Type eleType) {
  return eleType.isInteger() || arithOp == ReduceOpKind::Prod || arithOp == ReduceOpKind::OrI ||
         arithOp == ReduceOpKind::XorI;
}

int64_t refineReduceExtraBufferSize(ShapedType srcType, int64_t srcAllocTotalSize, int64_t reductionDim,
                                    ReduceOpKind arithOp) {
  if (!srcType.hasStaticShape()) {
    return refineReduceExtraBufferSizeDynamic(srcType, srcAllocTotalSize, reductionDim, arithOp);
  }

  Type eleType = srcType.getElementType();
  const int numPerBlock = static_cast<int>(getNumPerBlockTy(eleType));
  const int numPerRepeat = static_cast<int>(getNumPerRepeatTy(eleType));
  int64_t rDim = srcType.getShape()[reductionDim];
  int64_t aDim = reductionDim == 0 ? 1 : srcType.getShape()[0];
  const ReduceExtraBufferParams params{srcType, srcAllocTotalSize, reductionDim, rDim,
                                       aDim,    numPerBlock,       numPerRepeat, arithOp};

  if (isIntegerLikeReduceOp(arithOp, eleType)) {
    return refineReduceExtraBufferSizeInteger(params);
  }
  if (eleType.isF32() || eleType.isF16()) {
    return refineReduceExtraBufferSizeFloat(params);
  }
  return srcAllocTotalSize;
}

int64_t getExtraBufferSizeForReduceOpSingleDim(ShapedType srcType, int64_t srcAllocTotalSize, int64_t reductionDim,
                                               ReduceOpKind arithOp) {
  assert(srcAllocTotalSize >= 0);

  if (isArgminOrArgmaxKind(arithOp)) {
    int64_t rank = srcType.getRank();
    int64_t elementBitWidth = srcType.getElementTypeBitWidth();
    assert(kVectorBlockSizeBit % elementBitWidth == 0);
    int64_t numElemPerBlock = kVectorBlockSizeBit / elementBitWidth;
    if (reductionDim == rank - 1) {
      return numElemPerBlock;
    }
    if (srcType.hasStaticShape()) {
      int64_t reductionDimLength = srcType.getShape()[reductionDim];
      int64_t totalBitLength =
        ceilFactor(reductionDimLength * kArgIndexBitWidth, kVectorBlockSizeBit) + kVectorBlockSizeBit;
      return totalBitLength / elementBitWidth;
    }
    return ceilFactor(static_cast<int64_t>(std::llround(kArgIndexSizeFactor * static_cast<double>(srcAllocTotalSize))),
                      numElemPerBlock);
  }
  if (arithOp == ReduceOpKind::Sum || arithOp == ReduceOpKind::Max || arithOp == ReduceOpKind::Min ||
      arithOp == ReduceOpKind::Prod || arithOp == ReduceOpKind::OrI || arithOp == ReduceOpKind::AndI) {
    if (reductionDim != srcType.getRank() - 1) {
      return srcAllocTotalSize;
    }
    return refineReduceExtraBufferSize(srcType, srcAllocTotalSize, reductionDim, arithOp);
  }
  if (arithOp == ReduceOpKind::XorI) {
    if (reductionDim != srcType.getRank() - 1) {
      int64_t elementPerBlock = kVectorBlockSizeBit / srcType.getElementTypeBitWidth();
      return srcAllocTotalSize + elementPerBlock;
    }
    return refineReduceExtraBufferSize(srcType, srcAllocTotalSize, reductionDim, arithOp);
  }
  return srcAllocTotalSize;
}

int64_t getExtraBufferSizeForReduceOp(ArrayRef<int64_t> reductionDims, ShapedType srcType, int64_t srcAllocTotalSize,
                                      ReduceOpKind arithOp) {
  int64_t bufSize = 0;
  for (int64_t reductionDim : reductionDims) {
    bufSize =
      std::max(bufSize, getExtraBufferSizeForReduceOpSingleDim(srcType, srcAllocTotalSize, reductionDim, arithOp));
  }
  return bufSize;
}

ReduceOpKind reduceKindFromOp(Operation *op) {
  return TypeSwitch<Operation *, ReduceOpKind>(op)
    .Case<arith::AddFOp, arith::AddIOp>([](auto) { return ReduceOpKind::Sum; })
    .Case<arith::MulFOp, arith::MulIOp>([](auto) { return ReduceOpKind::Prod; })
    .Case<arith::MaximumFOp, arith::MaxNumFOp>([](auto) { return ReduceOpKind::Max; })
    .Case<arith::MinimumFOp, arith::MinNumFOp>([](auto) { return ReduceOpKind::Min; })
    .Case<arith::OrIOp>([](auto) { return ReduceOpKind::OrI; })
    .Case<arith::AndIOp>([](auto) { return ReduceOpKind::AndI; })
    .Case<arith::XOrIOp>([](auto) { return ReduceOpKind::XorI; })
    .Default([](Operation *) { return ReduceOpKind::Sum; });
}
}  // namespace
namespace {
static int64_t OpTypeCode(Operation *op) {
  if (!op) {
    return kOpTypeUnknown;
  }
  return TypeSwitch<Operation *, int64_t>(op)
    .Case<memref::LoadOp>([](auto) { return kOpTypeMemRefLoad; })
    .Case<memref::StoreOp>([](auto) { return kOpTypeMemRefStore; })
    .Case<scf::ForOp>([](auto) { return kOpTypeScfFor; })
    .Case<scf::IfOp>([](auto) { return kOpTypeScfIf; })
    .Case<arith::SelectOp>([](auto) { return kOpTypeArithSelect; })
    .Case<arith::NegFOp>([](auto) { return kOpTypeArithNegF; })
    .Case<arith::ExtFOp, arith::ExtSIOp, arith::ExtUIOp>([](auto) { return kOpTypeArithExt; })
    .Default([](Operation *op) {
      if (op && (isa<arith::ArithDialect>(op->getDialect()) || isa<math::MathDialect>(op->getDialect()))) {
        return kOpTypeArithElemwise;
      }
      return kOpTypeUnknown;
    });
}

static bool isBufferEligibleForIntraOpInplace(const BufferInfo &info) { return info.isValid && !info.isScalar; }

// Exclude loads, stores, control flow and reductions.
static bool isArithOp(int64_t opType) {
  switch (opType) {
    case kOpTypeMemRefLoad:
    case kOpTypeMemRefStore:
    case kOpTypeScfFor:
    case kOpTypeScfIf:
    case kOpTypeArithReduce:
      return false;
    default:
      return true;
  }
}

static bool isScalarArithSelectOp(arith::SelectOp selectOp, const llvm::DenseMap<Value, int64_t> &bufMap,
                                  llvm::ArrayRef<BufferInfo> bufferList) {
  auto isScalarOperand = [&bufMap, &bufferList](Value v) {
    auto it = bufMap.find(v);
    if (it == bufMap.end()) {
      return false;
    }
    const int64_t idx = it->second;
    if (idx < 0 || idx >= static_cast<int64_t>(bufferList.size())) {
      return false;
    }
    return bufferList[idx].isScalar;
  };
  return isScalarOperand(selectOp.getTrueValue()) && isScalarOperand(selectOp.getFalseValue());
}

// Maps HIVM VAdd/VSub/VMax/... ISA inplace ops at tiled arith IR level.
static bool isIsaInplaceElemwiseOp(Operation *op) {
  return isa<arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp, arith::MulFOp, arith::MulIOp,
             arith::MaximumFOp, arith::MaxNumFOp, arith::MinimumFOp, arith::MinNumFOp, arith::OrIOp, arith::AndIOp>(op);
}

// Mirrors `MemPlan::IsReuseHIVMOp` / `isReusableVSelOp` at tiled arith IR level.
static bool isReusableArithSelectInplace(arith::SelectOp selectOp, const BufferInfo &gen, const BufferInfo &kill,
                                         const llvm::DenseMap<Value, int64_t> &bufMap,
                                         llvm::ArrayRef<BufferInfo> bufferList) {
  if (isScalarArithSelectOp(selectOp, bufMap, bufferList)) {
    return false;
  }
  const unsigned genBits = getElementTypeOrSelf(gen.elementType).getIntOrFloatBitWidth();
  const unsigned killBits = getElementTypeOrSelf(kill.elementType).getIntOrFloatBitWidth();
  if (genBits != killBits || gen.dimLoopIndices != kill.dimLoopIndices) {
    return false;
  }
  auto isKillSrcBuffer = [&bufMap, &kill](Value v) {
    auto it = bufMap.find(v);
    return it != bufMap.end() && it->second == kill.Index;
  };
  if (!isKillSrcBuffer(selectOp.getTrueValue()) && !isKillSrcBuffer(selectOp.getFalseValue())) {
    return false;
  }
  // Mirrors isReusableVSelOp: do not inplace onto condition memref (i1 cond, i64 src).
  auto condType = getElementTypeOrSelf(selectOp.getCondition().getType());
  auto srcType = getElementTypeOrSelf(selectOp.getTrueValue().getType());
  if (srcType.isInteger(kInt64BitWidth) && condType.isInteger(kInt1BitWidth)) {
    auto condIt = bufMap.find(selectOp.getCondition());
    if (condIt != bufMap.end() && condIt->second == kill.Index) {
      return false;
    }
  }
  return true;
}

static bool shouldBlockBrcCstInplaceReuse(Operation *op, unsigned operandIndex) {
  if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::MulSIExtendedOp, arith::MulUIExtendedOp, arith::DivFOp>(
        op)) {
    return false;
  }
  if (isa<arith::SelectOp>(op)) {
    return operandIndex > 0;
  }
  if (operandIndex == 1) {
    return true;
  }
  return isa<arith::AddFOp, arith::AddIOp, arith::MulFOp, arith::MulIOp>(op);
}

static bool isKillBrcCst(const MemoryPeakEstimator &est, Operation *op, const OpRecord &opRecord, int64_t killBufIdx,
                         ArrayRef<BufferInfo> bufferList) {
  if (!est.isMaterializedCstBufferIndex(killBufIdx)) {
    return false;
  }
  if (killBufIdx < 0 || killBufIdx >= static_cast<int64_t>(bufferList.size())) {
    return false;
  }
  const BufferInfo &killInfo = bufferList[static_cast<size_t>(killBufIdx)];
  for (unsigned i = 0; i < op->getNumOperands(); ++i) {
    Value operand = op->getOperand(i);
    if (!isConstantSsaValue(operand) || operand != killInfo.originalValue) {
      continue;
    }
    const int64_t matIdx = est.findMaterializedCstBufferIndex(operand, killInfo.dimLoopIndices);
    if (matIdx == killBufIdx && shouldBlockBrcCstInplaceReuse(op, i)) {
      return true;
    }
  }
  return false;
}

static int64_t inplaceChainMaxMultiNum(const BufferInfoUnionFind &uf, ArrayRef<BufferInfo> buffers, int64_t bufIdx) {
  const int64_t root = uf.find(bufIdx);
  int64_t maxMulti = 1;
  for (int64_t i = 0, n = static_cast<int64_t>(buffers.size()); i < n; ++i) {
    if (!buffers[i].isValid || uf.find(i) != root) {
      continue;
    }
    maxMulti = std::max(maxMulti, buffers[i].multiNum);
  }
  return maxMulti;
}

static int64_t refreshBufferTotalSizeIfChanged(const MemoryPeakEstimator &est, BufferInfo &info) {
  const int64_t recalculated = est.totalBitsfromBuffer(info);
  if (recalculated != info.totalBufferSize) {
    info.totalBufferSize = recalculated;
  }
  return recalculated;
}

static bool isReusableExtrabuffer(const MemoryPeakEstimator &est, Operation *op, const OpRecord &opRecord,
                                  int64_t opType) {
  if (opRecord.extraBufferSizes.size() > 1) {
    return true;
  }
  return opRecord.extraBufferSizes.size() == 1 && !est.hasInlineBroadcastLoopDims(op) && opType != kOpTypeArithNegF;
}

struct IntraOpInplaceReuseParams {
  const MemoryPeakEstimator &est;
  Operation *op;
  int64_t opType;
  const OpRecord &opRecord;
  const BufferInfo &gen;
  const BufferInfo &kill;
  const llvm::DenseMap<Value, int64_t> &bufMap;
  llvm::MutableArrayRef<BufferInfo> bufferList;
  const BufferInfoUnionFind &uf;
};

static bool checkIntraOpInplaceBroadcastReuse(const IntraOpInplaceReuseParams &params) {
  if (isKillBrcCst(params.est, params.op, params.opRecord, params.kill.Index, params.bufferList) &&
      !params.bufferList[static_cast<size_t>(params.kill.Index)].isValid) {
    return false;
  }
  return params.gen.dimLoopIndices == params.kill.dimLoopIndices;
}

static bool checkIntraOpInplaceElementTypeReuse(const IntraOpInplaceReuseParams &params) {
  if (params.gen.elementType == params.kill.elementType) {
    return true;
  }
  if (auto selectOp = dyn_cast<arith::SelectOp>(params.op)) {
    return isReusableArithSelectInplace(selectOp, params.gen, params.kill, params.bufMap, params.bufferList);
  }
  const unsigned genBits = getElementTypeOrSelf(params.gen.elementType).getIntOrFloatBitWidth();
  const unsigned killBits = getElementTypeOrSelf(params.kill.elementType).getIntOrFloatBitWidth();
  return (killBits % genBits == 0);
}

static bool isOpSupportingIntraOpInplace(const IntraOpInplaceReuseParams &params) {
  const int64_t killTotalBits =
    refreshBufferTotalSizeIfChanged(params.est, params.bufferList[static_cast<size_t>(params.kill.Index)]);
  const int64_t genTotalBits =
    refreshBufferTotalSizeIfChanged(params.est, params.bufferList[static_cast<size_t>(params.gen.Index)]);
  if (killTotalBits < genTotalBits) {
    return false;
  }
  if (inplaceChainMaxMultiNum(params.uf, params.bufferList, params.kill.Index) == MULTI_BUFFER_NUM &&
      params.gen.multiNum == MULTI_BUFFER_NUM) {
    return false;
  }

  if (!params.op || params.op->hasAttr(kReductionAxesStr)) {
    return false;
  }

  if (isIsaInplaceElemwiseOp(params.op) && !params.est.hasInlineBroadcastLoopDims(params.op) &&
      !params.est.hasInlineTransposeLoopDims(params.op)) {
    return true;
  }

  if (isReusableExtrabuffer(params.est, params.op, params.opRecord, params.opType)) {
    return false;
  }

  if (!isArithOp(params.opType)) {
    return false;
  }

  if (params.est.hasInlineTransposeLoopDims(params.op)) {
    return false;
  }

  if (params.est.hasInlineBroadcastLoopDims(params.op)) {
    return checkIntraOpInplaceBroadcastReuse(params);
  }

  return checkIntraOpInplaceElementTypeReuse(params);
}

static bool canIntraOpInplaceReuse(const IntraOpInplaceReuseParams &params) {
  if (params.gen.ignoreInplace || params.kill.ignoreInplace) {
    return false;
  }
  if (!isBufferEligibleForIntraOpInplace(params.gen) || !isBufferEligibleForIntraOpInplace(params.kill)) {
    return false;
  }
  return isOpSupportingIntraOpInplace(params);
}

static bool areConditionallyAliased(int64_t a, int64_t b, llvm::ArrayRef<ConditionalAliasEdge> edges) {
  for (const ConditionalAliasEdge &edge : edges) {
    if (!edge.hasCond) {
      continue;
    }
    if ((edge.a == a && edge.b == b) || (edge.a == b && edge.b == a)) {
      return true;
    }
  }
  return false;
}

static void recordConditionalAlias(llvm::SmallVectorImpl<ConditionalAliasEdge> &edges, int64_t a, int64_t b) {
  if (a < 0 || b < 0 || a == b) {
    return;
  }
  edges.push_back({a, b, true});
}

static int64_t inplaceChainEarliestAllocTime(const BufferInfoUnionFind &uf, ArrayRef<BufferInfo> buffers,
                                             int64_t bufIdx) {
  const int64_t root = uf.find(bufIdx);
  int64_t earliest = -1;
  for (int64_t i = 0, n = static_cast<int64_t>(buffers.size()); i < n; ++i) {
    if (!buffers[i].isValid || uf.find(i) != root || buffers[i].allocTime < 0) {
      continue;
    }
    if (earliest < 0) {
      earliest = buffers[i].allocTime;
    } else {
      earliest = std::min(earliest, buffers[i].allocTime);
    }
  }
  return earliest;
}

// `unite(earlier, later)` per `BufferInfoUnionFind` convention.
static void uniteBuffersByTimeline(BufferInfoUnionFind &uf, ArrayRef<BufferInfo> buffers, int64_t idxA, int64_t idxB) {
  if (idxA == idxB || uf.sameSet(idxA, idxB)) {
    return;
  }
  const int64_t timeA = buffers[idxA].allocTime;
  const int64_t timeB = buffers[idxB].allocTime;
  if (timeA <= timeB) {
    uf.unite(idxA, idxB);
  } else {
    uf.unite(idxB, idxA);
  }
}

static void getEnclosingScfForOps(Operation *op, SmallVectorImpl<scf::ForOp> &loops) {
  SmallVector<scf::ForOp, kSmallVectorSizeEight> innermostFirst;
  Region *region = op->getParentRegion();
  while (region) {
    Operation *parent = region->getParentOp();
    if (!parent) {
      break;
    }
    if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      innermostFirst.push_back(forOp);
    }
    region = parent->getParentRegion();
  }
  loops.clear();
  loops.reserve(innermostFirst.size());
  for (auto it = innermostFirst.rbegin(); it != innermostFirst.rend(); ++it) {
    loops.push_back(*it);
  }
}

static bool isOpInsideRegion(Operation *op, Region *region) {
  for (Region *cur = op->getParentRegion(); cur; cur = cur->getParentRegion()) {
    if (cur == region) {
      return true;
    }
  }
  return false;
}

static bool isScfRegionBlockInput(Value val, Operation *op) {
  auto blockArg = dyn_cast<BlockArgument>(val);
  if (!blockArg) {
    return false;
  }
  Block *ownerBlock = blockArg.getOwner();
  Region *ownerRegion = ownerBlock->getParent();
  if (!ownerRegion || !isOpInsideRegion(op, ownerRegion)) {
    return false;
  }
  Operation *parentOp = ownerRegion->getParentOp();
  if (auto forOp = dyn_cast<scf::ForOp>(parentOp)) {
    if (ownerBlock != &forOp.getRegion().front()) {
      return false;
    }
    return blockArg.getArgNumber() > 0;
  }
  if (isa<scf::IfOp>(parentOp)) {
    return blockArg.getArgNumber() > 0;
  }
  return false;
}

static std::optional<int64_t> memrefDimForIvOnAccess(Operation *MemrefOp, Value iv) {
  if (auto loadOp = dyn_cast<affine::AffineLoadOp>(MemrefOp)) {
    for (auto [d, idxVal] : llvm::enumerate(loadOp.getIndices())) {
      if (CommonUtils::valueDependsOnTarget(idxVal, iv)) {
        return static_cast<int64_t>(d);
      }
    }
  } else if (auto loadOp = dyn_cast<memref::LoadOp>(MemrefOp)) {
    for (auto [d, idxVal] : llvm::enumerate(loadOp.getIndices())) {
      if (CommonUtils::valueDependsOnTarget(idxVal, iv)) {
        return static_cast<int64_t>(d);
      }
    }
  } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(MemrefOp)) {
    for (auto [d, idxVal] : llvm::enumerate(storeOp.getIndices())) {
      if (CommonUtils::valueDependsOnTarget(idxVal, iv)) {
        return static_cast<int64_t>(d);
      }
    }
  } else if (auto storeOp = dyn_cast<memref::StoreOp>(MemrefOp)) {
    for (auto [d, idxVal] : llvm::enumerate(storeOp.getIndices())) {
      if (CommonUtils::valueDependsOnTarget(idxVal, iv)) {
        return static_cast<int64_t>(d);
      }
    }
  }
  return std::nullopt;
}

// Map memref dims to 1-based for-op ids using this MemrefOp's indices and enclosing loops.
static void inferDimLoopIndices(Operation *MemrefOp, int64_t memrefRank,
                                const llvm::DenseMap<scf::ForOp, int64_t> &forOpToIndex,
                                SmallVectorImpl<int64_t> &outIndices) {
  outIndices.assign(std::max<int64_t>(memrefRank, 0), 0);
  if (!MemrefOp || memrefRank <= 0) {
    return;
  }

  SmallVector<scf::ForOp, kSmallVectorSizeEight> loops;
  getEnclosingScfForOps(MemrefOp, loops);
  for (scf::ForOp forOp : loops) {
    auto it = forOpToIndex.find(forOp);
    if (it == forOpToIndex.end()) {
      continue;
    }
    std::optional<int64_t> dim = memrefDimForIvOnAccess(MemrefOp, forOp.getInductionVar());
    if (!dim) {
      continue;
    }
    outIndices[*dim] = it->second;
  }
}

static bool memRefLastAxisStrideNotOne(MemRefType memTy) {
  if (!memTy || memTy.getRank() == 0) {
    return false;
  }
  SmallVector<int64_t, kSmallVectorSizeFour> strides;
  int64_t offset = 0;
  if (failed(getStridesAndOffset(memTy, strides, offset)) || strides.empty()) {
    return false;
  }
  const int64_t lastStride = strides.back();
  return lastStride != ShapedType::kDynamic && lastStride != 1;
}

static int64_t DimLoopIndexToBound(int64_t loopIndex, ArrayRef<scf::ForOp> orderedForOps,
                                   const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  if (loopIndex < 0) {
    return -loopIndex;
  }
  if (loopIndex <= 0 || loopIndex > static_cast<int64_t>(orderedForOps.size())) {
    return 1;
  }
  scf::ForOp forOp = orderedForOps[static_cast<size_t>(loopIndex - 1)];
  auto it = tileUpperBoundPerLoop.find(forOp);
  if (it != tileUpperBoundPerLoop.end() && it->second > 0) {
    return it->second;
  }
  return 1;
}

static int64_t totalBitsFromShape(ArrayRef<int64_t> shape, Type elementType, bool alignTo256Block = true) {
  int64_t elems = std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
  int64_t bits = elems * static_cast<int64_t>(getElementTypeOrSelf(elementType).getIntOrFloatBitWidth());
  if (!alignTo256Block || bits <= 0) {
    return bits;
  }
  return ceilFactor(bits, kVectorBlockSizeBit);
}

// 32B = 256bit alignment on last axis element count: f16/bf16 -> 16, f32/i32 -> 8, i8 -> 32, etc.
static int64_t lastAxis32ByteAlignElems(Type elementType) {
  return akg::getBishengStrideAlignTargetForBits(akg::getElementBitWidth(elementType));
}

// Cast-like ops that change element type (cmp excluded).
static bool isCastLikeElementTypeChangingOp(Operation *op) {
  return isa<arith::ExtFOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncFOp, arith::TruncIOp, arith::BitcastOp,
             arith::IndexCastOp, arith::IndexCastUIOp, arith::UIToFPOp, arith::SIToFPOp, arith::FPToSIOp,
             arith::FPToUIOp>(op);
}

// Each buffer shape has at most one align-axis (negative dimLoopIndices entry).
static void rewriteAlignAxisElemsForElementType(SmallVectorImpl<int64_t> &dimLoopIndices, Type elementType) {
  if (dimLoopIndices.empty() || !elementType) {
    return;
  }
  const int64_t alignElems = lastAxis32ByteAlignElems(elementType);
  const auto alignAxisIt = std::find_if(dimLoopIndices.begin(), dimLoopIndices.end(),
                                        [](int64_t loopIdx) { return loopIdx < 0; });
  if (alignAxisIt != dimLoopIndices.end()) {
    *alignAxisIt = -alignElems;
  }
}

static ArrayRef<int64_t> positiveDimLoopIndicesPrefix(ArrayRef<int64_t> dimLoopIndices) {
  if (!dimLoopIndices.empty() && dimLoopIndices.back() < 0) {
    return dimLoopIndices.drop_back();
  }
  return dimLoopIndices;
}

static bool allPositiveDimLoopIndicesSame(ArrayRef<ArrayRef<int64_t>> nonScalarDimLoopIndices) {
  for (size_t i = 1; i < nonScalarDimLoopIndices.size(); ++i) {
    if (positiveDimLoopIndicesPrefix(nonScalarDimLoopIndices[i]) !=
        positiveDimLoopIndicesPrefix(nonScalarDimLoopIndices.front())) {
      return false;
    }
  }
  return true;
}

static bool shouldInheritAlignAxisFromBuffer(const BufferInfo &info) {
  if (info.dimLoopIndices.empty() || info.dimLoopIndices.back() >= 0) {
    return false;
  }
  return info.propagateAlignAxis;
}

static std::optional<int64_t> lastPositiveDimLoopIndex(ArrayRef<int64_t> dimLoopIndices) {
  const ArrayRef<int64_t> positive = positiveDimLoopIndicesPrefix(dimLoopIndices);
  if (positive.empty()) {
    return std::nullopt;
  }
  return positive.back();
}

struct InheritableAlignAxisInfo {
  int64_t alignAxisElems = 0;
  int64_t alignDim = 0;
};

static bool isWholeTiledLoopIndex(int64_t loopIndex, ArrayRef<scf::ForOp> orderedForOps,
                                  const llvm::DenseMap<scf::ForOp, bool> &isWholeTiledLoop) {
  if (loopIndex <= 0 || loopIndex > static_cast<int64_t>(orderedForOps.size())) {
    return false;
  }
  scf::ForOp forOp = orderedForOps[static_cast<size_t>(loopIndex - 1)];
  return isWholeTiledLoop.lookup(forOp);
}

static std::optional<InheritableAlignAxisInfo> inheritableAlignAxisInfoFromInputs(
  ArrayRef<int64_t> inputBufferIndexes, ArrayRef<BufferInfo> bufferList) {
  for (int64_t index : inputBufferIndexes) {
    if (index < 0 || index >= static_cast<int64_t>(bufferList.size())) {
      continue;
    }
    const BufferInfo &info = bufferList[static_cast<size_t>(index)];
    if (!shouldInheritAlignAxisFromBuffer(info)) {
      continue;
    }
    const std::optional<int64_t> alignDim = lastPositiveDimLoopIndex(info.dimLoopIndices);
    if (!alignDim) {
      continue;
    }
    InheritableAlignAxisInfo result;
    result.alignAxisElems = -info.dimLoopIndices.back();
    result.alignDim = *alignDim;
    return result;
  }
  return std::nullopt;
}

static bool hasWholeTiledLoopAfterAlignDim(ArrayRef<int64_t> outputDimLoopIndices, int64_t alignDim,
                                           ArrayRef<scf::ForOp> orderedForOps,
                                           const llvm::DenseMap<scf::ForOp, bool> &isWholeTiledLoop) {
  bool afterAlignDim = false;
  for (int64_t loopIdx : outputDimLoopIndices) {
    if (loopIdx < 0) {
      continue;
    }
    if (!afterAlignDim) {
      if (loopIdx == alignDim) {
        afterAlignDim = true;
      }
      continue;
    }
    if (isWholeTiledLoopIndex(loopIdx, orderedForOps, isWholeTiledLoop)) {
      return true;
    }
  }
  return false;
}

static void appendInheritedAlignAxis(SmallVectorImpl<int64_t> &dimLoopIndices, int64_t alignAxisElems,
                                     Type outputElementType, Operation *op) {
  if (alignAxisElems <= 0 || dimLoopIndices.empty()) {
    return;
  }
  dimLoopIndices.push_back(-alignAxisElems);
  if (isCastLikeElementTypeChangingOp(op)) {
    rewriteAlignAxisElemsForElementType(dimLoopIndices, outputElementType);
  }
}

static bool forLoopTileSizeIsZero(int64_t loopIndex, ArrayRef<scf::ForOp> orderedForOps,
                                  const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  if (loopIndex <= 0 || loopIndex > static_cast<int64_t>(orderedForOps.size())) {
    return false;
  }
  scf::ForOp forOp = orderedForOps[static_cast<size_t>(loopIndex - 1)];
  auto it = tileUpperBoundPerLoop.find(forOp);
  return it == tileUpperBoundPerLoop.end() || it->second <= 0;
}

static bool isActiveTileLoopIndex(int64_t loopIndex, ArrayRef<scf::ForOp> orderedForOps,
                                  const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  if (loopIndex < 0) {
    return true;
  }
  if (loopIndex <= 0 || loopIndex > static_cast<int64_t>(orderedForOps.size())) {
    return false;
  }
  scf::ForOp forOp = orderedForOps[static_cast<size_t>(loopIndex - 1)];
  auto it = tileUpperBoundPerLoop.find(forOp);
  // tile size 1 is erased before shape inference; only tile size > 1 enters dimLoopIndices.
  return it != tileUpperBoundPerLoop.end() && it->second > 1;
}

static void filterActiveTileDimLoopIndices(ArrayRef<int64_t> in, SmallVectorImpl<int64_t> &out,
                                           ArrayRef<scf::ForOp> orderedForOps,
                                           const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  out.clear();
  std::copy_if(in.begin(), in.end(), std::back_inserter(out), [orderedForOps, &tileUpperBoundPerLoop](int64_t loopIdx) {
    return isActiveTileLoopIndex(loopIdx, orderedForOps, tileUpperBoundPerLoop);
  });
}

static bool storeAxisOrderMatchesForNesting(ArrayRef<int64_t> memrefDimLoopIndices,
                                            ArrayRef<int64_t> forNestingOrder) {
  size_t nestingPos = 0;
  for (int64_t loopIdx : memrefDimLoopIndices) {
    if (loopIdx <= 0) {
      continue;
    }
    while (nestingPos < forNestingOrder.size() && forNestingOrder[nestingPos] != loopIdx) {
      ++nestingPos;
    }
    if (nestingPos >= forNestingOrder.size()) {
      return false;
    }
    ++nestingPos;
  }
  return true;
}

static bool memrefActiveDimOrderMatchesLoopNesting(
  Operation *memrefOp, int64_t memrefRank, const llvm::DenseMap<scf::ForOp, int64_t> &forOpToIndex,
  ArrayRef<scf::ForOp> orderedForOps, const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop,
  ArrayRef<int64_t> forNestingOrder) {
  SmallVector<int64_t, kSmallVectorSizeEight> rawDimLoopIndices;
  inferDimLoopIndices(memrefOp, memrefRank, forOpToIndex, rawDimLoopIndices);
  SmallVector<int64_t, kSmallVectorSizeFour> activeDimLoopIndices;
  filterActiveTileDimLoopIndices(rawDimLoopIndices, activeDimLoopIndices, orderedForOps, tileUpperBoundPerLoop);
  return storeAxisOrderMatchesForNesting(activeDimLoopIndices, forNestingOrder);
}

static bool storeLastAxisTileZeroWithOtherTiledAxes(memref::StoreOp storeOp,
                                                    const llvm::DenseMap<scf::ForOp, int64_t> &forOpToIndex,
                                                    ArrayRef<scf::ForOp> orderedForOps,
                                                    const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  const auto memTy = dyn_cast<MemRefType>(storeOp.getMemRef().getType());
  if (!memTy || memTy.getRank() == 0) {
    return false;
  }
  SmallVector<int64_t, kSmallVectorSizeEight> rawStoreDimLoopIndices;
  inferDimLoopIndices(storeOp, memTy.getRank(), forOpToIndex, rawStoreDimLoopIndices);
  if (rawStoreDimLoopIndices.empty()) {
    return false;
  }
  if (!forLoopTileSizeIsZero(rawStoreDimLoopIndices.back(), orderedForOps, tileUpperBoundPerLoop)) {
    return false;
  }
  for (size_t dim = 0; dim + 1 < rawStoreDimLoopIndices.size(); ++dim) {
    if (isActiveTileLoopIndex(rawStoreDimLoopIndices[dim], orderedForOps, tileUpperBoundPerLoop)) {
      return true;
    }
  }
  return false;
}

static void appendIfYieldUseChainSuccessors(Value v, scf::YieldOp yieldOp, scf::IfOp ifOp,
                                            SmallVectorImpl<Value> &worklist,
                                            llvm::SmallPtrSet<Value, kSmallVectorSizeSixteen> &visited) {
  for (unsigned i = 0; i < yieldOp.getNumOperands(); ++i) {
    if (yieldOp.getOperand(i) != v || i >= ifOp.getNumResults()) {
      continue;
    }
    if (visited.insert(ifOp.getResult(i)).second) {
      worklist.push_back(ifOp.getResult(i));
    }
  }
}

static void appendUseChainSuccessorValues(Value v, Operation *user, SmallVectorImpl<Value> &worklist,
                                          llvm::SmallPtrSet<Value, kSmallVectorSizeSixteen> &visited) {
  if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
    Operation *parent = yieldOp->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      for (auto [yieldVal, forRes] : llvm::zip(yieldOp.getOperands(), forOp.getResults())) {
        if (yieldVal == v && visited.insert(forRes).second) {
          worklist.push_back(forRes);
        }
      }
    } else if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
      appendIfYieldUseChainSuccessors(v, yieldOp, ifOp, worklist, visited);
    }
    return;
  }
  for (Value res : user->getResults()) {
    if (visited.insert(res).second) {
      worklist.push_back(res);
    }
  }
}

static std::optional<int64_t> lastVectorizedLoopIndexBeforeNonVectorizedLastAxis(
  ArrayRef<int64_t> rawDimLoopIndices, ArrayRef<scf::ForOp> orderedForOps,
  const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  if (rawDimLoopIndices.size() < 2 ||
      !forLoopTileSizeIsZero(rawDimLoopIndices.back(), orderedForOps, tileUpperBoundPerLoop)) {
    return std::nullopt;
  }
  std::optional<int64_t> lastVectorizedLoop;
  for (size_t dim = 0; dim + 1 < rawDimLoopIndices.size(); ++dim) {
    if (isActiveTileLoopIndex(rawDimLoopIndices[dim], orderedForOps, tileUpperBoundPerLoop)) {
      lastVectorizedLoop = rawDimLoopIndices[dim];
    }
  }
  return lastVectorizedLoop;
}

struct StoreChainAlignAxisInfo {
  bool applyAlignAxis = false;
};

static StoreChainAlignAxisInfo resolveLoadUseChainStoreAlignAxisInfo(
  Value loadResult, const llvm::DenseMap<scf::ForOp, int64_t> &forOpToIndex, ArrayRef<scf::ForOp> orderedForOps,
  const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop) {
  StoreChainAlignAxisInfo info;
  llvm::SmallPtrSet<Value, kSmallVectorSizeSixteen> visited;
  SmallVector<Value, kSmallVectorSizeEight> worklist;
  visited.insert(loadResult);
  worklist.push_back(loadResult);
  for (size_t i = 0; i < worklist.size(); ++i) {
    Value v = worklist[i];
    for (Operation *user : v.getUsers()) {
      if (auto storeOp = dyn_cast<memref::StoreOp>(user)) {
        if (storeOp.getValue() != v) {
          continue;
        }
        const auto memTy = dyn_cast<MemRefType>(storeOp.getMemRef().getType());
        if (!memTy || memTy.getRank() == 0) {
          continue;
        }
        SmallVector<int64_t, kSmallVectorSizeEight> rawStoreDimLoopIndices;
        inferDimLoopIndices(storeOp, memTy.getRank(), forOpToIndex, rawStoreDimLoopIndices);
        if (!storeLastAxisTileZeroWithOtherTiledAxes(storeOp, forOpToIndex, orderedForOps, tileUpperBoundPerLoop)) {
          continue;
        }
        if (const std::optional<int64_t> lastVectorizedLoop =
              lastVectorizedLoopIndexBeforeNonVectorizedLastAxis(rawStoreDimLoopIndices, orderedForOps,
                                                                 tileUpperBoundPerLoop);
            lastVectorizedLoop) {
          // Non-contiguous stores require the same physical padding for full
          // and partial tiles; a dynamic tail does not make the store contiguous.
          info.applyAlignAxis = true;
        }
        continue;
      }
      if (auto loadOp = dyn_cast<memref::LoadOp>(user)) {
        if (visited.insert(loadOp.getResult()).second) {
          worklist.push_back(loadOp.getResult());
        }
        continue;
      }
      appendUseChainSuccessorValues(v, user, worklist, visited);
    }
  }
  return info;
}

static int64_t TotalBitsFromDimLoopIndicesInBroadcast(ArrayRef<int64_t> dimLoopIndices, Type elementType,
                                                      ArrayRef<scf::ForOp> orderedForOps,
                                                      const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop,
                                                      bool alignBufferSizeTo256Bits) {
  if (dimLoopIndices.empty()) {
    return static_cast<int64_t>(getElementTypeOrSelf(elementType).getIntOrFloatBitWidth());
  }
  SmallVector<int64_t, kSmallVectorSizeFour> bounds;
  bounds.reserve(dimLoopIndices.size());
  std::transform(dimLoopIndices.begin(), dimLoopIndices.end(), std::back_inserter(bounds),
                 [orderedForOps, &tileUpperBoundPerLoop](int64_t loopIndex) {
                   return DimLoopIndexToBound(loopIndex, orderedForOps, tileUpperBoundPerLoop);
                 });
  if (!bounds.empty()) {
    bounds.back() = ceilFactor(bounds.back(), lastAxis32ByteAlignElems(elementType));
  }
  return totalBitsFromShape(bounds, elementType, alignBufferSizeTo256Bits);
}

static void collectInputShapeInfo(ArrayRef<int64_t> inputBufferIndexes, ArrayRef<BufferInfo> bufferList,
                                  bool &hasScalarInput, bool &hasVectorInput,
                                  SmallVectorImpl<ArrayRef<int64_t>> &nonScalarDimLoopIndices) {
  hasScalarInput = false;
  hasVectorInput = false;
  nonScalarDimLoopIndices.clear();
  for (int64_t index : inputBufferIndexes) {
    if (index < 0 || index >= static_cast<int64_t>(bufferList.size())) {
      continue;
    }
    const BufferInfo &inputInfo = bufferList[static_cast<size_t>(index)];
    // Materialized broadcast constants keep output dimLoopIndices but originate from scalar SSA.
    if (inputInfo.isScalar || isConstantSsaValue(inputInfo.originalValue)) {
      hasScalarInput = true;
      continue;
    }
    hasVectorInput = true;
    nonScalarDimLoopIndices.push_back(inputInfo.dimLoopIndices);
  }
}

struct LoopTileContext {
  ArrayRef<scf::ForOp> orderedForOps;
  const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop;
  const llvm::DenseMap<scf::ForOp, bool> &isWholeTiledLoop;
  bool alignBufferSizeTo256Bits;
};

struct InlineBrcExtraBufferContext {
  ArrayRef<int64_t> outputDimLoopIndices;
  Type outputElementType;
  ArrayRef<BufferInfo> bufferList;
  Operation *op;
  const MemoryPeakEstimator &est;
  ArrayRef<scf::ForOp> orderedForOps;
  const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop;
  const llvm::DenseMap<scf::ForOp, bool> &isWholeTiledLoop;
  int64_t outputUpperLimitElems;
  bool needScalarTmpForUnsupportedVS;
  bool alignBufferSizeTo256Bits;
};

static InlineBrcExtraBufferContext makeInlineBrcExtraBufferContext(const BufferInfo &outputBufferInfo,
                                                                   ArrayRef<BufferInfo> bufferList, Operation *op,
                                                                   const MemoryPeakEstimator &est,
                                                                   const LoopTileContext &loopTileCtx) {
  const int64_t outputTotalBits = TotalBitsFromDimLoopIndicesInBroadcast(
    outputBufferInfo.dimLoopIndices, outputBufferInfo.elementType, loopTileCtx.orderedForOps,
    loopTileCtx.tileUpperBoundPerLoop, loopTileCtx.alignBufferSizeTo256Bits);
  const unsigned outputBitWidth = getElementTypeOrSelf(outputBufferInfo.elementType).getIntOrFloatBitWidth();
  const int64_t outputUpperLimitElems =
    outputBitWidth == 0 ? 0 : outputTotalBits / static_cast<int64_t>(outputBitWidth);
  const bool needScalarTmpForUnsupportedVS =
    isa<arith::SubFOp, arith::SubIOp, arith::DivFOp, arith::DivSIOp, arith::DivUIOp>(op);
  return InlineBrcExtraBufferContext{outputBufferInfo.dimLoopIndices,
                                     outputBufferInfo.elementType,
                                     bufferList,
                                     op,
                                     est,
                                     loopTileCtx.orderedForOps,
                                     loopTileCtx.tileUpperBoundPerLoop,
                                     loopTileCtx.isWholeTiledLoop,
                                     outputUpperLimitElems,
                                     needScalarTmpForUnsupportedVS,
                                     loopTileCtx.alignBufferSizeTo256Bits};
}

static int64_t computeLastAxisAlignBrcElems(const InlineBrcExtraBufferContext &ctx,
                                            ArrayRef<int64_t> inputDimLoopIndices, int64_t numPerBlock) {
  const int64_t rank = static_cast<int64_t>(ctx.outputDimLoopIndices.size());
  if (rank <= 1) {
    return numPerBlock;
  }
  const int64_t secondLastLoop = ctx.outputDimLoopIndices[static_cast<size_t>(rank - kSecondFromEndOffset)];
  const bool srcHasSecondLast = llvm::is_contained(inputDimLoopIndices, secondLastLoop);
  if (srcHasSecondLast && secondLastLoop > 0 &&
    secondLastLoop <= static_cast<int64_t>(ctx.orderedForOps.size())) {
    scf::ForOp forOp = ctx.orderedForOps[static_cast<size_t>(secondLastLoop - 1)];
    if (!ctx.isWholeTiledLoop.lookup(forOp)) {
      return std::max<int64_t>(2 * ctx.outputUpperLimitElems, kSrcNumPerRepeatOfVBRCBIntrin * numPerBlock);
    }
  }
  if (!srcHasSecondLast) {
    return numPerBlock;
  }
  const int64_t secondLastBound = DimLoopIndexToBound(secondLastLoop, ctx.orderedForOps, ctx.tileUpperBoundPerLoop);
  if (secondLastBound == 1) {
    return numPerBlock;
  }
  return numPerBlock * ceilFactor(secondLastBound, kSrcNumPerRepeatOfVBRCBIntrin);
}

static void appendBroadcastMismatchExtraBuffer(const InlineBrcExtraBufferContext &ctx, OpRecord &rec,
                                               Type inputElementType) {
  const Type elemTy = inputElementType ? inputElementType : ctx.outputElementType;
  rec.extraBufferSizes.push_back(TotalBitsFromDimLoopIndicesInBroadcast(
    ctx.outputDimLoopIndices, elemTy, ctx.orderedForOps, ctx.tileUpperBoundPerLoop, ctx.alignBufferSizeTo256Bits));
}

static void appendNormalInlineBrcExtraBufferForInput(int64_t index, const InlineBrcExtraBufferContext &ctx,
                                                     OpRecord &rec) {
  if (index < 0 || index >= static_cast<int64_t>(ctx.bufferList.size())) {
    return;
  }
  const BufferInfo &inputInfo = ctx.bufferList[static_cast<size_t>(index)];

  const Type srcElemTy = inputInfo.elementType ? inputInfo.elementType : ctx.outputElementType;
  const unsigned srcBitWidth = getElementTypeOrSelf(srcElemTy).getIntOrFloatBitWidth();
  if (srcBitWidth == 0) {
    return;
  }
  const int64_t numPerBlock = getNumPerBlockTy(srcElemTy);

  const bool isBrcCstInput =
    isKillBrcCst(ctx.est, ctx.op, rec, index, ctx.bufferList) && !ctx.bufferList[static_cast<size_t>(index)].isValid;
  if (isBrcCstInput && ctx.needScalarTmpForUnsupportedVS) {
    rec.extraBufferSizes.push_back(numPerBlock * static_cast<int64_t>(srcBitWidth));
    return;
  }

  if (ctx.outputDimLoopIndices.empty() ||
      llvm::is_contained(inputInfo.dimLoopIndices, ctx.outputDimLoopIndices.back())) {
    return;
  }

  const int64_t lastAxisInlineBrcElems = computeLastAxisAlignBrcElems(ctx, inputInfo.dimLoopIndices, numPerBlock);
  if (lastAxisInlineBrcElems > 0) {
    rec.extraBufferSizes.push_back(lastAxisInlineBrcElems * static_cast<int64_t>(srcBitWidth));
  }
}

static int64_t findInputBuffer(Value value, ArrayRef<int64_t> inputs, ArrayRef<BufferInfo> buffers) {
  auto it = llvm::find_if(inputs, [&](int64_t id) {
    return id >= 0 && id < static_cast<int64_t>(buffers.size()) && buffers[id].originalValue == value;
  });
  return it == inputs.end() ? -1 : *it;
}

static void appendSelectInlineBroadcastExtraBuffers(arith::SelectOp selectOp, ArrayRef<int64_t> inputBufferIndexes,
                                                    const InlineBrcExtraBufferContext &ctx, OpRecord &rec) {
  for (Value operand : {selectOp.getTrueValue(), selectOp.getFalseValue()}) {
    const int64_t index = findInputBuffer(operand, inputBufferIndexes, ctx.bufferList);
    if (index < 0) {
      continue;
    }
    const BufferInfo &inputInfo = ctx.bufferList[static_cast<size_t>(index)];
    const bool isBrcCstInput =
      ctx.est.isMaterializedCstBufferIndex(index) || isConstantSsaValue(inputInfo.originalValue);
    if (!isBrcCstInput && !inputInfo.dimLoopIndices.empty()) {
      if (ArrayRef(inputInfo.dimLoopIndices) != ctx.outputDimLoopIndices) {
        appendBroadcastMismatchExtraBuffer(ctx, rec, inputInfo.elementType);
      }
      appendNormalInlineBrcExtraBufferForInput(index, ctx, rec);
      continue;
    }
    if (isKillBrcCst(ctx.est, ctx.op, rec, index, ctx.bufferList)) {
      continue;
    }
    if (ArrayRef(inputInfo.dimLoopIndices) != ctx.outputDimLoopIndices) {
      appendBroadcastMismatchExtraBuffer(ctx, rec, inputInfo.elementType);
    }
  }
}

static void appendCmpInlineBroadcastExtraBuffers(ArrayRef<int64_t> inputBufferIndexes,
                                                 const InlineBrcExtraBufferContext &ctx, OpRecord &rec) {
  for (int64_t index : inputBufferIndexes) {
    if (index < 0 || index >= static_cast<int64_t>(ctx.bufferList.size())) {
      continue;
    }
    const BufferInfo &inputInfo = ctx.bufferList[static_cast<size_t>(index)];
    const bool isBrcCstInput =
      ctx.est.isMaterializedCstBufferIndex(index) || isConstantSsaValue(inputInfo.originalValue);
    if (isBrcCstInput) {
      continue;
    }
    if (ArrayRef(inputInfo.dimLoopIndices) != ctx.outputDimLoopIndices) {
      appendBroadcastMismatchExtraBuffer(ctx, rec, inputInfo.elementType);
    }
  }
}

static void setInlineBroadcastExtraBufferSize(ArrayRef<int64_t> inputBufferIndexes, OpRecord &rec,
                                              const InlineBrcExtraBufferContext &ctx) {
  if (!ctx.op) {
    return;
  }

  if (auto selectOp = dyn_cast<arith::SelectOp>(ctx.op)) {
    appendSelectInlineBroadcastExtraBuffers(selectOp, inputBufferIndexes, ctx, rec);
    return;
  }

  if (isa<arith::CmpIOp, arith::CmpFOp>(ctx.op)) {
    appendCmpInlineBroadcastExtraBuffers(inputBufferIndexes, ctx, rec);
    return;
  }

  for (int64_t index : inputBufferIndexes) {
    appendNormalInlineBrcExtraBufferForInput(index, ctx, rec);
  }
}

static std::string scfForLoopSig(scf::ForOp forOp);

static std::string loadIndexValueSig(Value v) {
  if (!v) {
    return "null";
  }
  if (auto blockArg = dyn_cast<BlockArgument>(v)) {
    Block *block = blockArg.getOwner();
    if (block && block->isEntryBlock()) {
      if (auto forOp = dyn_cast<scf::ForOp>(block->getParentOp())) {
        // Induction var (arg 0) or iter_args (arg >= 1) of a scf.for body block.
        return "larg" + std::to_string(blockArg.getArgNumber()) + "(" + scfForLoopSig(forOp) + ")";
      }
    }
    return "ba" + std::to_string(blockArg.getArgNumber());
  }
  if (auto constOp = v.getDefiningOp<arith::ConstantOp>()) {
    std::string s;
    llvm::raw_string_ostream os(s);
    constOp.getValue().print(os);
    os << ":" << v.getType();
    return "cst<" + os.str() + ">";
  }
  if (Operation *defOp = v.getDefiningOp()) {
    std::string s =
      "op<" + defOp->getName().getStringRef().str() + ">#" + std::to_string(cast<OpResult>(v).getResultNumber());
    return s;
  }
  return "val<" + std::to_string(reinterpret_cast<uintptr_t>(v.getAsOpaquePointer())) + ">";
}

static std::string scfForLoopSig(scf::ForOp forOp) {
  SmallVector<scf::ForOp, kSmallVectorSizeEight> chain;
  scf::ForOp cur = forOp;
  while (cur) {
    chain.push_back(cur);
    Operation *parent = cur->getParentRegion() ? cur->getParentRegion()->getParentOp() : nullptr;
    cur = parent ? dyn_cast<scf::ForOp>(parent) : scf::ForOp();
  }
  std::string s;
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    s += "(" + loadIndexValueSig((*it).getLowerBound()) + "," + loadIndexValueSig((*it).getUpperBound()) + "," +
         loadIndexValueSig((*it).getStep()) + ")";
  }
  return s;
}

}  // namespace

MemoryPeakEstimator::MemoryPeakEstimator(PeakAnalysisInput input) : input_(std::move(input)) {}

void MemoryPeakEstimator::buildForOpWalkOrder_() {
  if (!orderedForOps_.empty()) {
    return;
  }
  if (!input_.func) {
    return;
  }
  llvm::StringMap<int64_t> sigToIndex;
  input_.func.walk([this, &sigToIndex](scf::ForOp forOp) {
    const std::string sig = scfForLoopSig(forOp);
    int64_t idx;
    if (auto it = sigToIndex.find(sig); it != sigToIndex.end()) {
      idx = it->second;
    } else {
      idx = static_cast<int64_t>(orderedForOps_.size()) + 1;
      sigToIndex[sig] = idx;
      orderedForOps_.push_back(forOp);
    }
    forOpToIndex_[forOp] = idx;
  });
}

// Propagate bounds between equivalent sibling loops before treating unit
// tiles as scalar. Reuse the same signatures as shape inference.
void MemoryPeakEstimator::normalizeTileBounds() {
  auto &bounds = input_.tileUpperBoundPerLoop;
  if (forOpToIndex_.size() != orderedForOps_.size()) {
    SmallVector<int64_t> maxima(orderedForOps_.size() + 1, 0);
    for (auto [loop, index] : forOpToIndex_) maxima[index] = std::max(maxima[index], bounds.lookup(loop));
    for (auto [loop, index] : forOpToIndex_) {
      if (maxima[index] > 0 && bounds.lookup(loop) <= 0) bounds[loop] = maxima[index];
    }
  }
  SmallVector<scf::ForOp> units;
  for (auto [loop, width] : bounds) {
    if (width == 1) units.push_back(loop);
  }
  for (auto loop : units) bounds.erase(loop);
}

void MemoryPeakEstimator::DimLoopIndicesToShape(ArrayRef<int64_t> dimLoopIndices,
                                                SmallVectorImpl<int64_t> &outBounds) const {
  outBounds.clear();
  outBounds.reserve(dimLoopIndices.size());
  std::transform(
    dimLoopIndices.begin(), dimLoopIndices.end(), std::back_inserter(outBounds),
    [this](int64_t loopIndex) { return DimLoopIndexToBound(loopIndex, orderedForOps_, input_.tileUpperBoundPerLoop); });
}

int64_t MemoryPeakEstimator::totalBitsfromBuffer(const BufferInfo &info) const {
  if (info.isScalar) {
    return static_cast<int64_t>(getElementTypeOrSelf(info.elementType).getIntOrFloatBitWidth());
  }
  if (info.dimLoopIndices.empty()) {
    int64_t bits = 1;
    if (input_.alignBufferSizeTo256Bits && bits > 0) {
      bits = ceilFactor(bits, kVectorBlockSizeBit);
    }
    return bits;
  }
  SmallVector<int64_t, kSmallVectorSizeFour> bounds;
  DimLoopIndicesToShape(info.dimLoopIndices, bounds);
  if (!info.ptoDimAlignElems.empty()) {
    std::transform(bounds.begin(), bounds.end(), info.ptoDimAlignElems.begin(), bounds.begin(),
                   [](int64_t extent, int64_t unit) { return ceilFactor(extent, unit); });
    return totalBitsFromShape(bounds, info.elementType, false);
  }
  // Share the physical row layout with ArithToHIVM's buffer-size marks.
  // Appended alignment axes are already represented in these storage bounds.
  if (input_.alignBufferSizeTo256Bits) {
    return akg::computeBishengStructuredNpuVectorStorageBytes(bounds, bounds, info.elementType) *
           akg::kNpuBitsPerByte;
  }
  return totalBitsFromShape(bounds, info.elementType, false);
}

void MemoryPeakEstimator::assignBlockInputBufferAllocTime_(scf::ForOp forOp, int64_t opTimeIndex) {
  Block &body = forOp.getRegion().front();
  for (BlockArgument arg : body.getArguments()) {
    if (arg.getArgNumber() == 0) {
      continue;  // induction var has no buffer
    }
    auto it = bufferInfoIndexMap_.find(arg);
    if (it == bufferInfoIndexMap_.end()) {
      continue;
    }
    BufferInfo &info = bufferInfoList_[static_cast<size_t>(it->second)];
    if (input_.planVecAllocations) recordReductionSeed(forOp, arg, info, opTimeIndex);
    if (info.allocTime < 0) {
      info.allocTime = opTimeIndex;
    }
  }
}

static bool isInsideScfForBody(Operation *op) {
  Region *region = op->getParentRegion();
  while (region) {
    Operation *parent = region->getParentOp();
    if (!parent) {
      return false;
    }
    if (isa<scf::ForOp>(parent)) {
      return true;
    }
    region = parent->getParentRegion();
  }
  return false;
}

void MemoryPeakEstimator::inferEnclosingDimLoopIndices_(Operation *op, SmallVectorImpl<int64_t> &outIndices) const {
  SmallVector<scf::ForOp, kSmallVectorSizeEight> loops;
  getEnclosingScfForOps(op, loops);
  inferDimLoopIndicesFromForOps_(loops, outIndices);
}

void MemoryPeakEstimator::inferDimLoopIndicesFromForOps_(ArrayRef<scf::ForOp> loops,
                                                         SmallVectorImpl<int64_t> &outIndices) const {
  llvm::DenseSet<int64_t> seen;
  outIndices.clear();
  for (scf::ForOp forOp : loops) {
    auto reduceIt = input_.isReduceXorAllVectorizeLoop.find(forOp);
    if (reduceIt != input_.isReduceXorAllVectorizeLoop.end() && reduceIt->second) {
      continue;
    }
    auto tileIt = input_.tileUpperBoundPerLoop.find(forOp);
    if (tileIt == input_.tileUpperBoundPerLoop.end() || tileIt->second <= 1) {
      continue;
    }
    auto it = forOpToIndex_.find(forOp);
    if (it == forOpToIndex_.end()) {
      continue;
    }
    if (seen.insert(it->second).second) {
      outIndices.push_back(it->second);
    }
  }
}

void MemoryPeakEstimator::inferIterArgDimLoopIndices_(scf::ForOp owningFor,
                                                      SmallVectorImpl<int64_t> &outIndices) const {
  SmallVector<scf::ForOp, kSmallVectorSizeEight> loops;
  getEnclosingScfForOps(owningFor, loops);
  loops.push_back(owningFor);
  inferDimLoopIndicesFromForOps_(loops, outIndices);
}

bool MemoryPeakEstimator::isScfRegionIterArgBuffer_(const BufferInfo &info) {
  auto blockArg = dyn_cast<BlockArgument>(info.originalValue);
  if (!blockArg || blockArg.getArgNumber() == 0) {
    return false;
  }
  Block *block = blockArg.getOwner();
  if (!block || !block->isEntryBlock()) {
    return false;
  }
  return isa<scf::ForOp, scf::IfOp>(block->getParentOp());
}

int64_t MemoryPeakEstimator::resolveOperandBufferIndex_(Value input, Operation *op) {
  if (auto mapIt = bufferInfoIndexMap_.find(input); mapIt != bufferInfoIndexMap_.end()) {
    return mapIt->second;
  }
  if (!isScfRegionBlockInput(input, op)) {
    return -1;
  }

  const int64_t valIndex = static_cast<int64_t>(bufferInfoList_.size());
  bufferInfoList_.push_back(BufferInfo{});
  BufferInfo &inputBufferInfo = bufferInfoList_[static_cast<size_t>(valIndex)];
  inputBufferInfo.Index = valIndex;
  inputBufferInfo.OriginOpRecordIndex = -1;
  inputBufferInfo.elementType = input.getType();
  inputBufferInfo.originalValue = input;
  if (auto blockArg = dyn_cast<BlockArgument>(input)) {
    if (auto owningFor = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
      if (blockArg.getArgNumber() > 0) {
        inferIterArgDimLoopIndices_(owningFor, inputBufferInfo.dimLoopIndices);
      } else {
        inferEnclosingDimLoopIndices_(op, inputBufferInfo.dimLoopIndices);
      }
    } else {
      inferEnclosingDimLoopIndices_(op, inputBufferInfo.dimLoopIndices);
    }
  } else {
    inferEnclosingDimLoopIndices_(op, inputBufferInfo.dimLoopIndices);
  }
  filterActiveTileDimLoopIndices(inputBufferInfo.dimLoopIndices, inputBufferInfo.dimLoopIndices, orderedForOps_,
                                 input_.tileUpperBoundPerLoop);
  inputBufferInfo.isValid = isInsideScfForBody(op);
  inputBufferInfo.totalBufferSize = totalBitsfromBuffer(inputBufferInfo);
  bufferInfoIndexMap_[input] = valIndex;
  return valIndex;
}

int64_t MemoryPeakEstimator::getOrCreateBlockInputBufferIndex_(Value input, const OpRecord &rec, Operation *op) {
  const int64_t valIndex = resolveOperandBufferIndex_(input, op);
  if (valIndex < 0) {
    return -1;
  }
  if (bufferInfoList_[static_cast<size_t>(valIndex)].OriginOpRecordIndex < 0) {
    bufferInfoList_[static_cast<size_t>(valIndex)].OriginOpRecordIndex = rec.Index;
  }
  return valIndex;
}

int64_t MemoryPeakEstimator::getOrCreateBrcCstBuffer_(Value cst, ArrayRef<int64_t> dimLoopIndices, OpRecord &rec,
                                                      Operation *op) {
  SmallVector<int64_t, kSmallVectorSizeEight> filteredDimLoopIndices;
  filterActiveTileDimLoopIndices(dimLoopIndices, filteredDimLoopIndices, orderedForOps_, input_.tileUpperBoundPerLoop);

  BrcCstKey key;
  key.cst = cst;
  key.dimLoopIndices.assign(filteredDimLoopIndices.begin(), filteredDimLoopIndices.end());
  if (std::optional<int64_t> existingIdx = findBrcCstBufferIndex(brcCstBufferMap_, key)) {
    return *existingIdx;
  }

  const int64_t valIndex = static_cast<int64_t>(bufferInfoList_.size());
  bufferInfoList_.push_back(BufferInfo{});
  BufferInfo &materializedInfo = bufferInfoList_[static_cast<size_t>(valIndex)];
  materializedInfo.Index = valIndex;
  materializedInfo.OriginOpRecordIndex = rec.Index;
  materializedInfo.originalValue = cst;
  materializedInfo.elementType = getElementTypeOrSelf(cst.getType());
  materializedInfo.dimLoopIndices.assign(filteredDimLoopIndices.begin(), filteredDimLoopIndices.end());
  materializedInfo.isScalar = false;
  materializedInfo.isValid = true;
  materializedInfo.totalBufferSize = totalBitsfromBuffer(materializedInfo);
  brcCstBufferMap_.push_back({key, valIndex});
  rec.generatedBufferIndexes.push_back(valIndex);
  return valIndex;
}

bool MemoryPeakEstimator::isMaterializedCstBufferIndex(int64_t bufIdx) const {
  for (const auto &[key, idx] : brcCstBufferMap_) {
    (void)key;
    if (idx == bufIdx) {
      return true;
    }
  }
  return false;
}

int64_t MemoryPeakEstimator::findMaterializedCstBufferIndex(Value cst, ArrayRef<int64_t> dimLoopIndices) const {
  SmallVector<int64_t, kSmallVectorSizeEight> filteredDimLoopIndices;
  filterActiveTileDimLoopIndices(dimLoopIndices, filteredDimLoopIndices, orderedForOps_, input_.tileUpperBoundPerLoop);

  BrcCstKey key;
  key.cst = cst;
  key.dimLoopIndices.assign(filteredDimLoopIndices.begin(), filteredDimLoopIndices.end());
  if (std::optional<int64_t> idx = findBrcCstBufferIndex(brcCstBufferMap_, key)) {
    return *idx;
  }
  return -1;
}

// A folded loop emits its operations into its enclosing block, where identical whole tiles can share a CSE key.
void MemoryPeakEstimator::setMaterializationScope(EquivalentOpKey &key, Operation *op, scf::ForOp loop) {
  key.materializationScope = op->getBlock();
  if (!loop || op->getBlock() != loop.getBody()) return;
  auto load = dyn_cast<memref::LoadOp>(op);
  const auto tile = getLoopTile(loop);
  const bool whole = tile.coversWholeLoop();
  const bool foldedRead = foldsReductionLoop(loop);
  if (!load && !whole && isCastLikeElementTypeChangingOp(op)) load = op->getOperand(0).getDefiningOp<memref::LoadOp>();
  if (load &&
      (whole || (foldedRead && load.getIndices().size() == 1 && load.getIndices().front() == loop.getInductionVar()))) {
    bool written = false;
    input_.func.walk([&](memref::StoreOp store) { written |= store.getMemRef() == load.getMemRef(); });
    if (!written && llvm::all_of(load.getIndices(), [](Value index) {
          return isa<BlockArgument>(index) || index.getDefiningOp<arith::ConstantIndexOp>();
        }))
      key.materializationScope = loop->getBlock();
  } else if (whole && isMemoryEffectFree(op) && op->getNumRegions() == 0) {
    key.materializationScope = loop->getBlock();
  }
  if (key.materializationScope != op->getBlock() && op->getNumResults() == 1) {
    key.foldedShape = {tile.width, tile.tail};
    key.foldedResult = op->getResult(0).getType();
  }
}

EquivalentOpKey MemoryPeakEstimator::buildEquivalentOpKeyFromRecord_(Operation *op, Operation *enclosingFor,
                                                                     ArrayRef<int64_t> orderedInputBufferIndexes) {
  EquivalentOpKey key;
  if (input_.planVecAllocations) {
    setMaterializationScope(key, op, dyn_cast_or_null<scf::ForOp>(enclosingFor));
  } else if (input_.separateLoopScopes) {
    // Unfused vector loops reload their inputs even when their index expressions match.
    key.enclosingFor = enclosingFor;
  }
  key.opType = OpTypeCode(op);
  key.opName = op->getName().getStringRef();

  auto appendOperandEntry = [&key, op, orderedInputBufferIndexes](unsigned operandIndex) {
    OperandEquivalenceEntry entry;
    const int64_t bufIdx =
      operandIndex < orderedInputBufferIndexes.size() ? orderedInputBufferIndexes[operandIndex] : -1;
    if (bufIdx >= 0) {
      entry.bufferIndex = bufIdx;
    } else {
      entry.value = op->getOperand(operandIndex);
    }
    key.inputOperands.push_back(entry);
  };

  if (isa<memref::LoadOp>(op)) {
    auto loadOp = cast<memref::LoadOp>(op);
    key.inputOperands.reserve(1 + loadOp.getIndices().size());
    appendOperandEntry(0);
    for (Value idx : loadOp.getIndices()) {
      OperandEquivalenceEntry entry;
      entry.indexSig = loadIndexValueSig(idx);
      key.inputOperands.push_back(entry);
    }
  } else {
    key.inputOperands.reserve(op->getNumOperands());
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      appendOperandEntry(i);
    }
  }

  auto resolveValueBuffer = [this, op](Value val) -> std::optional<int64_t> {
    const int64_t idx = resolveOperandBufferIndex_(val, op);
    if (idx < 0) {
      return std::nullopt;
    }
    return idx;
  };
  key.normalizedAttrs = normalizeOpAttrDictionary(op->getAttrDictionary(), op, resolveValueBuffer);
  return key;
}

Operation *MemoryPeakEstimator::innermostEnclosingScfFor(Operation *op) {
  Region *region = op->getParentRegion();
  while (region) {
    Operation *parent = region->getParentOp();
    if (!parent) {
      return nullptr;
    }
    if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      auto it = input_.isReduceXorAllVectorizeLoop.find(forOp);
      if (it != input_.isReduceXorAllVectorizeLoop.end() && it->second) {
        region = parent->getParentRegion();
        continue;
      }
      return parent;
    }
    region = parent->getParentRegion();
  }
  return nullptr;
}

static int64_t bufferIndexFromYieldValue(Value yieldVal, const llvm::DenseMap<Value, int64_t> &bufferInfoIndexMap,
                                         const llvm::DenseMap<Operation *, int64_t> &perOpIndexMap,
                                         llvm::ArrayRef<OpRecord> perOpList) {
  if (Operation *definingOp = yieldVal.getDefiningOp()) {
    if (auto defOpIt = perOpIndexMap.find(definingOp); defOpIt != perOpIndexMap.end()) {
      return perOpList[defOpIt->second].outputBufferIndex;
    }
  }
  if (auto yieldIt = bufferInfoIndexMap.find(yieldVal); yieldIt != bufferInfoIndexMap.end()) {
    return yieldIt->second;
  }
  return -1;
}

static void mapYieldedResultsToBufferIndexes(ArrayRef<Value> results, ArrayRef<Value> yieldValues,
                                             llvm::DenseMap<Value, int64_t> &bufferInfoIndexMap,
                                             const llvm::DenseMap<Operation *, int64_t> &perOpIndexMap,
                                             llvm::ArrayRef<OpRecord> perOpList) {
  const unsigned n = std::min(results.size(), yieldValues.size());
  for (unsigned i = 0; i < n; ++i) {
    const int64_t bufIdx = bufferIndexFromYieldValue(yieldValues[i], bufferInfoIndexMap, perOpIndexMap, perOpList);
    if (bufIdx >= 0) {
      bufferInfoIndexMap[results[i]] = bufIdx;
    }
  }
}

OpRecord &MemoryPeakEstimator::createBaseOpRecord_(Operation *op) {
  int64_t opIndex = static_cast<int64_t>(perOpList_.size());
  perOpList_.push_back(OpRecord{});
  OpRecord &rec = perOpList_[opIndex];
  perOpIndexMap_[op] = opIndex;
  rec.Index = opIndex;
  rec.sourceOp = op;
  rec.opType = OpTypeCode(op);
  rec.outputBufferIndex = -1;
  return rec;
}

void MemoryPeakEstimator::initPerOpForForOp_(scf::ForOp forOp) {
  OpRecord &rec = createBaseOpRecord_(forOp);
  if (forOp.getNumResults() == 0) {
    return;
  }
  auto yieldOp = cast<scf::YieldOp>(forOp.getRegion().front().getTerminator());
  SmallVector<Value, kSmallVectorSizeFour> forResults(forOp.getResults().begin(), forOp.getResults().end());
  SmallVector<Value, kSmallVectorSizeFour> yieldValues(yieldOp.getOperands().begin(), yieldOp.getOperands().end());
  mapYieldedResultsToBufferIndexes(forResults, yieldValues, bufferInfoIndexMap_, perOpIndexMap_, perOpList_);
  if (auto outIt = bufferInfoIndexMap_.find(forOp.getResult(0)); outIt != bufferInfoIndexMap_.end()) {
    rec.outputBufferIndex = outIt->second;
  }
}

void MemoryPeakEstimator::initPerOpForIfOp_(scf::IfOp ifOp) {
  OpRecord &rec = createBaseOpRecord_(ifOp);
  if (ifOp.getNumResults() == 0) {
    return;
  }
  scf::YieldOp yieldOp = nullptr;
  if (Block *elseBlock = ifOp.elseBlock()) {
    yieldOp = cast<scf::YieldOp>(elseBlock->getTerminator());
  } else {
    yieldOp = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
  }
  SmallVector<Value, kSmallVectorSizeFour> ifResults(ifOp.getResults().begin(), ifOp.getResults().end());
  SmallVector<Value, kSmallVectorSizeFour> yieldValues(yieldOp.getOperands().begin(), yieldOp.getOperands().end());
  mapYieldedResultsToBufferIndexes(ifResults, yieldValues, bufferInfoIndexMap_, perOpIndexMap_, perOpList_);
  if (auto outIt = bufferInfoIndexMap_.find(ifOp.getResult(0)); outIt != bufferInfoIndexMap_.end()) {
    rec.outputBufferIndex = outIt->second;
  }
}

void MemoryPeakEstimator::InferOutputBufferShape_(BufferInfo &outputBufferInfo, Operation *op, OpRecord &rec,
                                                  bool recordInlineBroadcastExtraBuffer) {
  if (isa<memref::LoadOp>(op) || isa<memref::StoreOp>(op)) {
    Value memrefVal;
    if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
      memrefVal = loadOp.getMemref();
    } else {
      memrefVal = cast<memref::StoreOp>(op).getMemRef();
    }
    auto memTy = cast<MemRefType>(memrefVal.getType());
    if (memTy.getRank() == 0) {
      outputBufferInfo.dimLoopIndices.clear();
      return;
    }
    SmallVector<int64_t, kSmallVectorSizeEight> rawDimLoopIndices;
    inferDimLoopIndices(op, memTy.getRank(), forOpToIndex_, rawDimLoopIndices);

    bool appendAlignAxis = false;
    int64_t alignAxisElems = 1;
    bool propagateAlignAxis = false;
    if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
      const Type elemTy = outputBufferInfo.elementType ? outputBufferInfo.elementType : memTy.getElementType();
      const LoadAlignAxisResolution resolution = resolveLoadAppendAlignAxis_(loadOp, rawDimLoopIndices, elemTy);
      appendAlignAxis = resolution.appendAlignAxis;
      alignAxisElems = resolution.alignAxisElems;
      propagateAlignAxis = resolution.propagateAlignAxis;
    }

    filterActiveTileDimLoopIndices(rawDimLoopIndices, outputBufferInfo.dimLoopIndices, orderedForOps_,
                                   input_.tileUpperBoundPerLoop);
    if (appendAlignAxis && !outputBufferInfo.dimLoopIndices.empty()) {
      outputBufferInfo.dimLoopIndices.push_back(-alignAxisElems);
      outputBufferInfo.propagateAlignAxis = propagateAlignAxis;
    }
    return;
  }

  inferShapeFromInput_(rec.inputBufferIndexes, outputBufferInfo, rec, op, recordInlineBroadcastExtraBuffer);
}

LoadAlignAxisResolution MemoryPeakEstimator::resolveLoadAppendAlignAxis_(memref::LoadOp loadOp,
                                                                          ArrayRef<int64_t> rawDimLoopIndices,
                                                                          Type elemTy) const {
  LoadAlignAxisResolution resolution;
  if (!rawDimLoopIndices.empty() &&
      forLoopTileSizeIsZero(rawDimLoopIndices.back(), orderedForOps_, input_.tileUpperBoundPerLoop)) {
    resolution.appendAlignAxis = true;
    if (const std::optional<int64_t> lastVectorizedLoop = lastVectorizedLoopIndexBeforeNonVectorizedLastAxis(
          rawDimLoopIndices, orderedForOps_, input_.tileUpperBoundPerLoop)) {
      if (!isWholeTiledLoopIndex(*lastVectorizedLoop, orderedForOps_, input_.isWholeTiledLoop)) {
        resolution.propagateAlignAxis = true;
      }
    }
  }
  const StoreChainAlignAxisInfo storeChainInfo = resolveLoadUseChainStoreAlignAxisInfo(
    loadOp.getResult(), forOpToIndex_, orderedForOps_, input_.tileUpperBoundPerLoop);
  if (storeChainInfo.applyAlignAxis) {
    resolution.appendAlignAxis = true;
    resolution.propagateAlignAxis = true;
  }
  if (const auto memTy = dyn_cast<MemRefType>(loadOp.getMemRef().getType());
      memTy && memRefLastAxisStrideNotOne(memTy)) {
    resolution.appendAlignAxis = true;
    resolution.propagateAlignAxis = true;
  }
  if (resolution.appendAlignAxis) {
    resolution.alignAxisElems = lastAxis32ByteAlignElems(elemTy);
  }
  return resolution;
}

void MemoryPeakEstimator::inferShapeFromInput_(ArrayRef<int64_t> inputBufferIndexes, BufferInfo &outputBufferInfo,
                                               OpRecord &rec, Operation *op, bool recordInlineBroadcastExtraBuffer) {
  outputBufferInfo.dimLoopIndices.clear();
  outputBufferInfo.propagateAlignAxis = false;

  bool hasScalarInput = false;
  bool hasVectorInput = false;
  SmallVector<ArrayRef<int64_t>, kSmallVectorSizeFour> nonScalarDimLoopIndices;
  collectInputShapeInfo(inputBufferIndexes, bufferInfoList_, hasScalarInput, hasVectorInput, nonScalarDimLoopIndices);
  if (nonScalarDimLoopIndices.empty()) {
    return;
  }

  const std::optional<InheritableAlignAxisInfo> inheritableAlignAxis =
    inheritableAlignAxisInfoFromInputs(inputBufferIndexes, bufferInfoList_);

  outputBufferInfo.isScalar = false;
  const bool allSame = nonScalarDimLoopIndices.size() <= 1 || allPositiveDimLoopIndicesSame(nonScalarDimLoopIndices);
  if (allSame) {
    const ArrayRef<int64_t> positiveShape = positiveDimLoopIndicesPrefix(nonScalarDimLoopIndices.front());
    outputBufferInfo.dimLoopIndices.assign(positiveShape.begin(), positiveShape.end());
  } else {
    inferEnclosingDimLoopIndices_(op, outputBufferInfo.dimLoopIndices);
  }
  filterActiveTileDimLoopIndices(outputBufferInfo.dimLoopIndices, outputBufferInfo.dimLoopIndices, orderedForOps_,
                                 input_.tileUpperBoundPerLoop);

  if (inheritableAlignAxis &&
      !hasWholeTiledLoopAfterAlignDim(outputBufferInfo.dimLoopIndices, inheritableAlignAxis->alignDim, orderedForOps_,
                                      input_.isWholeTiledLoop)) {
    appendInheritedAlignAxis(outputBufferInfo.dimLoopIndices, inheritableAlignAxis->alignAxisElems,
                             outputBufferInfo.elementType, op);
    outputBufferInfo.propagateAlignAxis = true;
  }

  const bool needExtraBuffer =
    (hasScalarInput && hasVectorInput) || (nonScalarDimLoopIndices.size() >= kMinDimsForLastAxis && !allSame);
  if (recordInlineBroadcastExtraBuffer && needExtraBuffer) {
    inlineBroadcasts_.emplace_back(rec.Index, outputBufferInfo.Index);
    modelInlineBroadcast(rec, outputBufferInfo);
  }
}
void MemoryPeakEstimator::modelInlineBroadcast(OpRecord &rec, const BufferInfo &output) {
  const LoopTileContext loopTileCtx{orderedForOps_, input_.tileUpperBoundPerLoop, input_.isWholeTiledLoop,
                                    input_.alignBufferSizeTo256Bits};
  const auto ctx = makeInlineBrcExtraBufferContext(output, bufferInfoList_, rec.sourceOp, *this, loopTileCtx);
  setInlineBroadcastExtraBufferSize(rec.inputBufferIndexes, rec, ctx);
}

void MemoryPeakEstimator::initReduceOps_(int64_t recIndex, int64_t bufferIndex, Operation *op) {
  // Reserve both virtual records and the result before taking references.
  if (perOpList_.capacity() < perOpList_.size() + 2) perOpList_.reserve(perOpList_.size() * 2 + 2);
  if (bufferInfoList_.size() == bufferInfoList_.capacity()) bufferInfoList_.reserve(bufferInfoList_.size() * 2 + 1);
  OpRecord &rec = perOpList_[recIndex];
  BufferInfo &outputBufferInfo = bufferInfoList_[bufferIndex];
  outputBufferInfo.isVirtual = true;

  SmallVector<int64_t, kSmallVectorSizeFour> loopAxes;
  auto arr = op->getAttrOfType<ArrayAttr>(kReductionAxesStr);
  for (Attribute a : arr) {
    if (auto ia = dyn_cast<IntegerAttr>(a)) {
      loopAxes.push_back(ia.getInt());
    }
  }

  int64_t virtualOpIndex = static_cast<int64_t>(perOpList_.size());
  perOpList_.push_back(OpRecord{});
  OpRecord &virtualOpRec = perOpList_[virtualOpIndex];
  rec.VirtualopIndexes.push_back(virtualOpIndex);
  virtualOpRec.Index = virtualOpIndex;
  virtualOpRec.sourceOp = op;
  virtualOpRec.isVirtualOp = true;
  virtualOpRec.VirtualIndex = 0;
  virtualOpRec.opType = OpTypeCode(op);
  virtualOpRec.inputBufferIndexes = rec.inputBufferIndexes;
  virtualOpRec.outputBufferIndex = rec.outputBufferIndex;

  int64_t virtualReduceOpIndex = static_cast<int64_t>(perOpList_.size());
  perOpList_.push_back(OpRecord{});
  OpRecord &virtualReduceOpRec = perOpList_[virtualReduceOpIndex];
  rec.VirtualopIndexes.push_back(virtualReduceOpIndex);
  virtualReduceOpRec.Index = virtualReduceOpIndex;
  virtualReduceOpRec.sourceOp = op;
  virtualReduceOpRec.isVirtualOp = true;
  virtualReduceOpRec.VirtualIndex = 1;
  virtualReduceOpRec.opType = kOpTypeArithReduce;
  virtualReduceOpRec.inputBufferIndexes = {rec.outputBufferIndex};

  int64_t reductionBufferInfoIndex = static_cast<int64_t>(bufferInfoList_.size());
  bufferInfoList_.push_back(BufferInfo{});
  BufferInfo &reductionBufferInfo = bufferInfoList_[reductionBufferInfoIndex];
  reductionBufferInfo.Index = reductionBufferInfoIndex;
  reductionBufferInfo.elementType = op->getResults()[0].getType();
  reductionBufferInfo.isValid = outputBufferInfo.isValid;

  SmallVector<int64_t, kSmallVectorSizeFour> reductionShapeIndices;
  SmallVector<scf::ForOp> enclosingLoops;
  if (input_.planVecAllocations) {
    // reduction_axes describes the original loop nest, before scalar axes
    // are removed from the vector shape.
    getEnclosingScfForOps(op, enclosingLoops);
  }
  llvm::SmallDenseSet<int64_t> reducedLoopIndices;
  for (int64_t axis : loopAxes) {
    if (axis >= 0 && axis < static_cast<int64_t>(enclosingLoops.size())) {
      reducedLoopIndices.insert(forOpToIndex_.lookup(enclosingLoops[axis]));
    }
  }
  for (auto [index, loopIndex] : llvm::enumerate(outputBufferInfo.dimLoopIndices)) {
    const bool reduced = input_.planVecAllocations ? reducedLoopIndices.contains(loopIndex)
                                                   : llvm::is_contained(loopAxes, static_cast<int64_t>(index));
    if (!reduced) {
      reductionShapeIndices.push_back(loopIndex);
    }
  }
  reductionBufferInfo.dimLoopIndices.assign(reductionShapeIndices.begin(), reductionShapeIndices.end());
  reductionBufferInfo.originalValue = outputBufferInfo.originalValue;
  reductionBufferInfo.totalBufferSize = totalBitsfromBuffer(reductionBufferInfo);
  reductionBufferInfo.OriginOpRecordIndex = virtualReduceOpIndex;
  virtualReduceOpRec.outputBufferIndex = reductionBufferInfoIndex;
  outputBufferInfo.OriginOpRecordIndex = virtualOpIndex;
  rec.outputBufferIndex = reductionBufferInfoIndex;
}

// Tile XOR needs a distinct destination and scratch. A compare consumed by XOR
// is unpacked with an INT32 select; a boolean splat reuses its ones/zeros tile.
static void modelPtoXorOperands(OpRecord &rec, BufferInfo &output, ArrayRef<BufferInfo> buffers) {
  auto op = dyn_cast<arith::XOrIOp>(rec.sourceOp);
  if (!op || op->hasAttr(kReductionAxesStr) || positiveDimLoopIndicesPrefix(output.dimLoopIndices).empty()) return;
  rec.ptoXorTempTiles = 1;
  if (!op.getType().isInteger(1)) return;

  llvm::SmallDenseSet<Value, 2> masks;
  for (Value operand : op->getOperands()) {
    if (isa_and_nonnull<arith::CmpIOp, arith::CmpFOp>(operand.getDefiningOp())) masks.insert(operand);
  }
  if (!masks.empty()) {
    output.elementType = IntegerType::get(op.getContext(), 32);
    rec.ptoXorTempTiles += masks.size() + llvm::count_if(op->getOperands(), isConstantSsaValue);
  } else {
    for (int64_t id : rec.inputBufferIndexes) {
      if (buffers[id].elementType.isInteger(32)) output.elementType = buffers[id].elementType;
    }
  }
}

void MemoryPeakEstimator::resolveLiteralInputs(OpRecord &rec, Operation *op,
                                               llvm::MutableArrayRef<int64_t> orderedInputBuffers) {
  BufferInfo shapeProbe;
  shapeProbe.elementType = op->getResult(0).getType();
  InferOutputBufferShape_(shapeProbe, op, rec, /*recordInlineBroadcastExtraBuffer=*/false);
  rec.inputBufferIndexes.clear();
  for (auto [idx, input] : llvm::enumerate(op->getOperands())) {
    auto &bufIdx = orderedInputBuffers[idx];
    if (isConstantSsaValue(input)) {
      bufIdx = getOrCreateBrcCstBuffer_(input, shapeProbe.dimLoopIndices, rec, op);
    }
    if (bufIdx >= 0) rec.inputBufferIndexes.push_back(bufIdx);
  }
}

int64_t MemoryPeakEstimator::lookupOrRegisterEquivalentOp(Operation *op, ArrayRef<int64_t> inputs) {
  Operation *loop = innermostEnclosingScfFor(op);
  if (!loop || op->hasAttr(kReductionAxesStr)) return -1;
  auto key = buildEquivalentOpKeyFromRecord_(op, loop, inputs);
  if (auto existing = findEquivalentOpBufferIndex(equivalentOpBufferMap_, key)) return *existing;
  if (op->getNumResults() <= 1) {
    const int64_t index = op->getNumResults() ? static_cast<int64_t>(bufferInfoList_.size()) : -1;
    equivalentOpBufferMap_.emplace_back(std::move(key), index);
  }
  return -1;
}

void MemoryPeakEstimator::initPerOpForGenericOp_(Operation *op) {
  OpRecord &rec = createBaseOpRecord_(op);

  llvm::SmallVector<int64_t, kSmallVectorSizeFour> orderedInputBuffers;
  orderedInputBuffers.reserve(op->getNumOperands());
  rec.inputBufferIndexes.clear();
  bool hasLiteral = false;
  for (Value input : op->getOperands()) {
    if (isConstantSsaValue(input)) {
      hasLiteral = true;
      orderedInputBuffers.push_back(-1);
      continue;
    }
    const int64_t bufIdx = getOrCreateBlockInputBufferIndex_(input, rec, op);
    orderedInputBuffers.push_back(bufIdx);
    if (bufIdx >= 0) {
      rec.inputBufferIndexes.push_back(bufIdx);
    }
  }

  if (hasLiteral && op->getNumResults()) resolveLiteralInputs(rec, op, orderedInputBuffers);
  int64_t valIndex = lookupOrRegisterEquivalentOp(op, orderedInputBuffers);
  if (!op->getNumResults()) return;

  Value output = op->getResult(0);
  if (valIndex < 0) {
    valIndex = static_cast<int64_t>(bufferInfoList_.size());
    bufferInfoList_.push_back(BufferInfo{});
    BufferInfo &outputBufferInfo = bufferInfoList_[valIndex];

    outputBufferInfo.OriginOpRecordIndex = rec.Index;
    outputBufferInfo.Index = valIndex;
    outputBufferInfo.elementType = output.getType();

    InferOutputBufferShape_(outputBufferInfo, op, rec);
    outputBufferInfo.elementType = output.getType();
    if (input_.ptoArch == PtoArch::Vector) modelPtoXorOperands(rec, outputBufferInfo, bufferInfoList_);
    outputBufferInfo.originalValue = output;
    outputBufferInfo.totalBufferSize = totalBitsfromBuffer(outputBufferInfo);

    if (!isInsideScfForBody(op) && !isa<memref::LoadOp>(op)) {
      outputBufferInfo.isValid = false;
    }
  }

  bufferInfoIndexMap_[output] = valIndex;
  rec.outputBufferIndex = valIndex;

  if (!op->hasAttr(kReductionAxesStr)) {
    return;
  }
  // A serial Y loop carries its ancestor's vector without a horizontal reduction.
  auto loop = op->getParentOfType<scf::ForOp>();
  if (input_.planVecAllocations && loop && loop->hasAttr(kReductionYLoopAttr) &&
      !input_.tileUpperBoundPerLoop.count(loop) && !bufferInfoList_[valIndex].dimLoopIndices.empty()) {
    return;
  }

  initReduceOps_(rec.Index, valIndex, op);
}

static void walkFuncBodyUntilReturn(func::FuncOp func, WalkOrder order,
                                    llvm::function_ref<void(Operation *)> callback) {
  for (Operation &rootOp : func.getBody().front()) {
    if (isa<func::ReturnOp>(&rootOp)) {
      break;
    }
    if (order == WalkOrder::PreOrder) {
      rootOp.walk<WalkOrder::PreOrder>(callback);
    } else {
      rootOp.walk<WalkOrder::PostOrder>(callback);
    }
  }
}

void MemoryPeakEstimator::initPerOp_() {
  equivalentOpBufferMap_.clear();
  brcCstBufferMap_.clear();
  walkFuncBodyUntilReturn(input_.func, WalkOrder::PostOrder, [this](Operation *op) {
    if (isa<scf::YieldOp>(op) || isa<func::ReturnOp>(op)) {
      return;
    }
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      initPerOpForForOp_(forOp);
      return;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      initPerOpForIfOp_(ifOp);
      return;
    }
    initPerOpForGenericOp_(op);
  });
}

void MemoryPeakEstimator::analyzeConditionalControlFlow_() {
  conditionalAliasEdges_.clear();

  walkFuncBodyUntilReturn(input_.func, WalkOrder::PostOrder, [this](Operation *op) {
    if (auto selectOp = dyn_cast<arith::SelectOp>(op)) {
      if (!isScalarArithSelectOp(selectOp, bufferInfoIndexMap_, bufferInfoList_)) {
        return;
      }
      auto resultIt = bufferInfoIndexMap_.find(selectOp.getResult());
      if (resultIt == bufferInfoIndexMap_.end()) {
        return;
      }
      const int64_t resultIdx = resultIt->second;

      auto markSelectOperand = [this, resultIdx](Value operand) {
        auto operandIt = bufferInfoIndexMap_.find(operand);
        if (operandIt == bufferInfoIndexMap_.end()) {
          return;
        }
        const int64_t operandIdx = operandIt->second;
        bufferInfoList_[operandIdx].ignoreInplace = true;
        recordConditionalAlias(conditionalAliasEdges_, resultIdx, operandIdx);
      };
      markSelectOperand(selectOp.getTrueValue());
      markSelectOperand(selectOp.getFalseValue());
      return;
    }

    auto ifOp = dyn_cast<scf::IfOp>(op);
    if (!ifOp) {
      return;
    }

    auto opIt = perOpIndexMap_.find(op);
    if (opIt == perOpIndexMap_.end()) {
      return;
    }

    if (ifOp.getNumResults() > 0) {
      auto thenYield = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
      scf::YieldOp elseYield = nullptr;
      if (Block *elseBlock = ifOp.elseBlock()) {
        elseYield = cast<scf::YieldOp>(elseBlock->getTerminator());
      }
      for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
        auto resultIt = bufferInfoIndexMap_.find(ifOp.getResult(i));
        if (resultIt == bufferInfoIndexMap_.end()) {
          continue;
        }
        const int64_t resultIdx = resultIt->second;
        auto recordIfYieldAlias = [this, resultIdx](Value yieldVal) {
          auto yieldIt = bufferInfoIndexMap_.find(yieldVal);
          if (yieldIt != bufferInfoIndexMap_.end()) {
            recordConditionalAlias(conditionalAliasEdges_, resultIdx, yieldIt->second);
          }
        };
        recordIfYieldAlias(thenYield.getOperand(i));
        if (elseYield) {
          recordIfYieldAlias(elseYield.getOperand(i));
        }
      }
    }
  });
}

static void dumpForLoopIndexMap(llvm::raw_ostream &os, func::FuncOp func,
                                const llvm::DenseMap<scf::ForOp, int64_t> &forOpToIndex,
                                const llvm::DenseMap<scf::ForOp, int64_t> &tileUpperBoundPerLoop,
                                const llvm::DenseMap<scf::ForOp, bool> &isWholeTiledLoop) {
  os << "     for-loop-index count=" << forOpToIndex.size() << '\n';
  if (!func) {
    return;
  }
  unsigned walkIdx = 0;
  func.walk([&forOpToIndex, &tileUpperBoundPerLoop, &isWholeTiledLoop, &os, &walkIdx](scf::ForOp forOp) {
    auto it = forOpToIndex.find(forOp);
    const int64_t loopIndex = it != forOpToIndex.end() ? it->second : -1;
    auto tileIt = tileUpperBoundPerLoop.find(forOp);
    const int64_t tile = tileIt != tileUpperBoundPerLoop.end() ? tileIt->second : 0;
    os << "       forWalk[" << walkIdx << "] index=" << loopIndex << " tile=" << tile << " wholeTiled=";
    if (auto wholeIt = isWholeTiledLoop.find(forOp); wholeIt != isWholeTiledLoop.end()) {
      os << (wholeIt->second ? 1 : 0);
    } else {
      os << '?';
    }
    os << " sig=" << scfForLoopSig(forOp) << " iv=";
    forOp.getInductionVar().print(os);
    os << '\n';
    ++walkIdx;
  });
}

static void dumpBufferDimLoopIndices(llvm::raw_ostream &os, ArrayRef<BufferInfo> bufferList) {
  os << "     buffer-dimLoops count=" << bufferList.size() << '\n';
  for (size_t i = 0; i < bufferList.size(); ++i) {
    const BufferInfo &info = bufferList[i];
    os << "       buffer[" << i << "] dimLoops=";
    dumpInt64IndexList(os, info.dimLoopIndices);
    os << " bits=" << info.totalBufferSize << " scalar=" << (info.isScalar ? 1 : 0)
       << " valid=" << (info.isValid ? 1 : 0) << '\n';
  }
}

void MemoryPeakEstimator::dumpInplaceChains(llvm::raw_ostream &os) const {
  llvm::DenseMap<int64_t, llvm::SmallVector<int64_t, kSmallVectorSizeFour>> chainBuffers;
  for (int64_t i = 0, n = static_cast<int64_t>(bufferInfoList_.size()); i < n; ++i) {
    const BufferInfo &info = bufferInfoList_[static_cast<size_t>(i)];
    if (!info.isValid) {
      continue;
    }
    const int64_t chainRoot = bufferInfoUnionFind_.empty() ? i : bufferInfoUnionFind_.find(i);
    chainBuffers[chainRoot].push_back(i);
  }
  for (const auto &entry : inplaceChainSummary_) {
    if (entry.second.isTempBuffer) {
      chainBuffers.try_emplace(entry.first);
    }
  }

  llvm::SmallVector<int64_t, kSmallVectorSizeEight> sortedRoots;
  sortedRoots.reserve(chainBuffers.size());
  std::transform(chainBuffers.begin(), chainBuffers.end(), std::back_inserter(sortedRoots),
                 [](const auto &entry) { return entry.first; });
  llvm::sort(sortedRoots);

  OpPrintingFlags printFlags;
  printFlags.elideLargeElementsAttrs();

  dumpOpRecordsSection(os, perOpList_, bufferInfoList_, printFlags);

  dumpForLoopIndexMap(os, input_.func, forOpToIndex_, input_.tileUpperBoundPerLoop, input_.isWholeTiledLoop);
  dumpBufferDimLoopIndices(os, bufferInfoList_);

  unsigned chainId = 0;
  for (int64_t chainRoot : sortedRoots) {
    const llvm::SmallVectorImpl<int64_t> &buffers = chainBuffers[chainRoot];
    os << "     inplace-chain[" << chainId++ << "] rep=" << chainRoot;
    if (auto summaryIt = inplaceChainSummary_.find(chainRoot); summaryIt != inplaceChainSummary_.end()) {
      dumpInplaceChainSummaryLine(os, summaryIt->second);
    }
    os << "       buffers=" << buffers.size() << '\n';

    if (buffers.empty()) {
      dumpTempBufferChainLine(os, chainRoot, perOpList_, printFlags);
    }

    llvm::SmallVector<int64_t, kSmallVectorSizeFour> sortedBufs(buffers.begin(), buffers.end());
    llvm::sort(sortedBufs);
    for (int64_t bufIdx : sortedBufs) {
      dumpChainBufferLine(os, bufIdx, bufferInfoList_[static_cast<size_t>(bufIdx)], perOpList_, printFlags);
    }
  }

  dumpEquivalentOpDedupSection(os, equivalentOpBufferMap_, bufferInfoList_, printFlags);
}

void MemoryPeakEstimator::assignGenBuffersAllocTime_(OpRecord &opRecord, int64_t opTimeIndex) {
  for (int64_t genIdx : opRecord.generatedBufferIndexes) {
    if (genIdx < 0 || genIdx >= static_cast<int64_t>(bufferInfoList_.size())) {
      continue;
    }
    BufferInfo &genBuffer = bufferInfoList_[static_cast<size_t>(genIdx)];
    if (isScfRegionIterArgBuffer_(genBuffer)) {
      continue;
    }
    if (genBuffer.allocTime < 0) {
      genBuffer.allocTime = opTimeIndex;
    }
  }
  if (opRecord.outputBufferIndex >= 0) {
    BufferInfo &outputBuffer = bufferInfoList_[opRecord.outputBufferIndex];
    if (isScfRegionIterArgBuffer_(outputBuffer)) {
      return;
    }
    if (outputBuffer.allocTime < 0) {
      if (!llvm::is_contained(opRecord.generatedBufferIndexes, opRecord.outputBufferIndex)) {
        opRecord.generatedBufferIndexes.push_back(opRecord.outputBufferIndex);
      }
      outputBuffer.allocTime = opTimeIndex;
    }
  }
}

void MemoryPeakEstimator::assignInputBufferFreeTime_(const OpRecord &opRecord, int64_t opTimeIndex) {
  for (int64_t inputIndex : opRecord.inputBufferIndexes) {
    if (llvm::is_contained(opRecord.expandedInputs, inputIndex)) continue;
    if (inputIndex < 0 || inputIndex >= static_cast<int64_t>(bufferInfoList_.size())) {
      continue;
    }
    if (isScfRegionIterArgBuffer_(bufferInfoList_[static_cast<size_t>(inputIndex)])) {
      continue;
    }
    if (isMaterializedCstBufferIndex(inputIndex) &&
        isKillBrcCst(*this, opRecord.sourceOp, opRecord, inputIndex, bufferInfoList_) &&
        !bufferInfoList_[static_cast<size_t>(inputIndex)].isValid) {
      continue;
    }
    bufferInfoList_[static_cast<size_t>(inputIndex)].freeTime = opTimeIndex;
  }
}

void MemoryPeakEstimator::assignIterArgFreeTimeAtForExit_(scf::ForOp forOp, int64_t opTimeIndex,
                                                          OpRecord &forOpRecord) {
  for (BlockArgument arg : forOp.getRegion().front().getArguments()) {
    if (arg.getArgNumber() == 0) {
      continue;
    }
    auto it = bufferInfoIndexMap_.find(arg);
    if (it == bufferInfoIndexMap_.end()) {
      continue;
    }
    const int64_t bufIdx = it->second;
    bufferInfoList_[static_cast<size_t>(bufIdx)].freeTime = opTimeIndex;
    forOpRecord.killedBufferIndexes.push_back(bufIdx);
  }
}

void MemoryPeakEstimator::assignVirtualOpTimeline_(const OpRecord &opRecord, int64_t &opTimeIndex) {
  for (int64_t index : opRecord.VirtualopIndexes) {
    TimelineOpIndexList.push_back(index);
    BufferInfo &virtualOutputBuffer = bufferInfoList_[perOpList_[index].outputBufferIndex];
    if (virtualOutputBuffer.allocTime < 0) {
      perOpList_[index].generatedBufferIndexes.push_back(perOpList_[index].outputBufferIndex);
      virtualOutputBuffer.allocTime = opTimeIndex;
    }


    perOpList_[index].opTimeIndex = opTimeIndex++;
  }
}

void MemoryPeakEstimator::assignForEntryTimeline_(scf::ForOp forOp, int64_t &opTimeIndex) {
  assignBlockInputBufferAllocTime_(forOp, opTimeIndex);
  opTimeIndex++;
}

void MemoryPeakEstimator::assignForExitTimeline_(Operation *op, int64_t &opTimeIndex) {
  auto forOp = dyn_cast<scf::ForOp>(op);
  if (!forOp) {
    return;
  }

  auto opIt = perOpIndexMap_.find(op);
  if (opIt == perOpIndexMap_.end()) {
    return;
  }
  OpRecord &opRecord = perOpList_[opIt->second];

  if (opRecord.outputBufferIndex != -1 && !bufferInfoList_[opRecord.outputBufferIndex].isValid) {
    return;
  }

  TimelineOpIndexList.push_back(opRecord.Index);

  assignIterArgFreeTimeAtForExit_(forOp, opTimeIndex, opRecord);
  opRecord.opTimeIndex = opTimeIndex++;
}

void MemoryPeakEstimator::assignOpTimeline_(Operation *op, int64_t &opTimeIndex) {
  if (isa<scf::ForOp>(op)) {
    return;
  }

  auto opIt = perOpIndexMap_.find(op);
  if (opIt == perOpIndexMap_.end()) {
    return;
  }
  OpRecord &opRecord = perOpList_[opIt->second];

  if (opRecord.outputBufferIndex != -1 && !bufferInfoList_[opRecord.outputBufferIndex].isValid) {
    return;
  }

  // handle if's bufferlifeTimeline
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (ifOp.getNumResults() == 0 && !isInsideScfForBody(op)) {
      return;
    }
  }

  if (opRecord.VirtualopIndexes.size() > 0) {
    assignVirtualOpTimeline_(opRecord, opTimeIndex);
    return;
  }

  // Equivalent-op dedup reuses an already-allocated output buffer; skip non-first ops in the chain.
  if (opRecord.outputBufferIndex >= 0 && opRecord.outputBufferIndex < static_cast<int64_t>(bufferInfoList_.size()) &&
      bufferInfoList_[static_cast<size_t>(opRecord.outputBufferIndex)].allocTime >= 0) {
    return;
  }

  TimelineOpIndexList.push_back(opRecord.Index);

  const bool skipGenAtControlFlowHeader = isa<scf::IfOp>(op);
  if (!skipGenAtControlFlowHeader) {
    assignGenBuffersAllocTime_(opRecord, opTimeIndex);
  }

  opRecord.opTimeIndex = opTimeIndex++;
}

// Model the same invariant reads and pure followers that Hoist moves after
// vectorization. A full vector axis disappears; a partial tile still depends
// on its offset and tail length and cannot be treated as invariant.
static bool isInvariantAfterVectorization(Value value, const PeakAnalysisInput &input,
                                          llvm::DenseMap<Value, bool> &invariant) {
  if (auto it = invariant.find(value); it != invariant.end()) {
    return it->second;
  }
  bool result = false;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    auto loop = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
    result =
      loop ? arg.getArgNumber() == 0 && (input.isWholeTiledLoop.lookup(loop) || input.unitParallelLoops.contains(loop))
           : isa<func::FuncOp>(arg.getOwner()->getParentOp());
  } else if (Operation *def = value.getDefiningOp()) {
    result = isMemoryEffectFree(def) && def->getNumRegions() == 0 && llvm::all_of(def->getOperands(), [&](Value v) {
               return isInvariantAfterVectorization(v, input, invariant);
             });
  }
  invariant[value] = result;
  return result;
}

static bool isInScfLoopNest(Operation *op, func::FuncOp func) {
  for (Operation *parent = op->getParentOp(); parent && parent != func; parent = parent->getParentOp()) {
    if (!isa<scf::ForOp>(parent)) return false;
  }
  return true;
}

bool MemoryPeakEstimator::canHoistAfterVectorization(Operation *op, llvm::DenseMap<Value, bool> &invariant) {
  auto load = dyn_cast<memref::LoadOp>(op);
  if (!isInScfLoopNest(op, input_.func) || (!load && !isMemoryEffectFree(op)) ||
      !llvm::all_of(op->getOperands(), [&](Value v) { return isInvariantAfterVectorization(v, input_, invariant); })) {
    return false;
  }
  if (!load) return true;
  bool written = false;
  input_.func.walk([&](memref::StoreOp store) { written |= store.getMemRef() == load.getMemRef(); });
  return !written;
}

void MemoryPeakEstimator::collectHoistedOps_() {
  scf::ForOp dispatchAxis;
  if (input_.singleAxisStaticLoop && input_.taskPipelineRoot && !input_.unitParallelLoops.empty()) {
    dispatchAxis = *input_.unitParallelLoops.begin();
  }
  llvm::DenseMap<Value, bool> invariant;
  llvm::DenseSet<int64_t> foldedAxes;
  if (input_.planVecAllocations) {
    for (auto entry : forOpToIndex_) {
      auto loop = cast<scf::ForOp>(entry.first);
      if (foldsLoopForHoist(loop)) {
        invariant[loop.getInductionVar()] = true;
        foldedAxes.insert(entry.second);
      }
    }
  }
  for (const OpRecord &rec : perOpList_) {
    Operation *op = rec.sourceOp;
    if (!op || op->getNumRegions() != 0 || rec.outputBufferIndex < 0) {
      continue;
    }
    const BufferInfo &info = bufferInfoList_[rec.outputBufferIndex];
    if (!info.isValid || !llvm::all_of(info.dimLoopIndices, [&](int64_t dim) {
          return dim < 0 || foldedAxes.contains(dim) ||
                 isWholeTiledLoopIndex(dim, orderedForOps_, input_.isWholeTiledLoop);
        })) {
      continue;
    }
    if (!canHoistAfterVectorization(op, invariant)) continue;
    hoistedOps_.insert(op);
    if (dispatchAxis &&
        llvm::any_of(op->getOperands(), [&](Value v) { return CommonUtils::valueDependsOnLoopIV(v, dispatchAxis); })) {
      taskHoists_.insert(op);
    }
    for (Value result : op->getResults()) invariant[result] = true;
  }
}

void MemoryPeakEstimator::extendLoopInvariantLifetimes_(int64_t lastOpTime) {
  for (BufferInfo &info : bufferInfoList_) {
    if (info.allocTime < 0) {
      continue;
    }
    const OpRecord &originRec = perOpList_[static_cast<size_t>(info.OriginOpRecordIndex)];
    const bool usedInLoop =
      hoistedOps_.contains(originRec.sourceOp) && llvm::any_of(perOpList_, [&](const OpRecord &user) {
        if (hoistedOps_.contains(user.sourceOp) || llvm::is_contained(user.expandedInputs, info.Index) ||
            !llvm::is_contained(user.inputBufferIndexes, info.Index))
          return false;
        if (!input_.planVecAllocations) return true;
        if (user.opTimeIndex < 0) return false;  // CSE removed this read.
        // A full vector tile erases its loop. The hoisted input dies at its
        // last SSA use unless a surviving outer loop needs it again.
        for (auto loop = user.sourceOp->getParentOfType<scf::ForOp>(); loop; loop = loop->getParentOfType<scf::ForOp>())
          if (retainsLoop(loop)) return true;
        return false;
      });
    const bool onlyExpanded = info.freeTime < 0 && allocationPlan_.indices.count({info.Index, false});
    if (usedInLoop || (!isInsideScfForBody(originRec.sourceOp) && !onlyExpanded)) {
      info.freeTime = lastOpTime;
    }
  }
}

void MemoryPeakEstimator::scheduleTaskHoists(int64_t &opTimeIndex) {
  pipelineEntry_ = opTimeIndex;
  if (taskHoists_.empty()) return;
  // Leave a slot for scratch that precedes the first hoisted instruction.
  ++opTimeIndex;
  for (Operation *op : taskHoists_) assignOpTimeline_(op, opTimeIndex);
}

void MemoryPeakEstimator::scheduleHoistedOps(int64_t &opTimeIndex) {
  SmallVector<Operation *> ops;
  for (const OpRecord &rec : perOpList_) {
    if (hoistedOps_.contains(rec.sourceOp) && !taskHoists_.contains(rec.sourceOp)) {
      ops.push_back(rec.sourceOp);
    }
  }
  // HoistLoopIndependentOps moves ready producers in rounds, preserving order within each round.
  for (auto first = ops.begin(); first != ops.end();) {
    Block *body = (*first)->getBlock();
    auto last = std::find_if(first, ops.end(), [body](Operation *op) { return op->getBlock() != body; });
    if (auto loop = dyn_cast<scf::ForOp>(body->getParentOp()); loop && isBlockVectorAxis(loop)) {
      llvm::DenseMap<Operation *, unsigned> depth;
      for (auto *op : llvm::make_range(first, last)) {
        unsigned level = 0;
        for (Value v : op->getOperands()) level = std::max(level, depth.lookup(v.getDefiningOp()));
        depth[op] = level + 1;
      }
      llvm::stable_sort(llvm::make_range(first, last),
                        [&](auto *a, auto *b) { return depth.lookup(a) < depth.lookup(b); });
    }
    first = last;
  }
  for (Operation *op : ops) assignOpTimeline_(op, opTimeIndex);
}

int64_t MemoryPeakEstimator::buildBufferTimeline() {
  // Establish definition order first. Broadcast lowering resolves the actual reads before liveness is finalized.
  int64_t opTimeIndex = 0;
  collectHoistedOps_();
  scheduleHoistedOps(opTimeIndex);
  if (!input_.planVecAllocations) {
    walkFuncBodyUntilReturn(input_.func, WalkOrder::PreOrder, [this, &opTimeIndex](Operation *op) {
      if (auto forOp = dyn_cast<scf::ForOp>(op)) assignForEntryTimeline_(forOp, opTimeIndex);
    });
  }
  auto schedule = [&](Operation *op, const WalkStage &stage) {
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (input_.planVecAllocations && stage.isBeforeAllRegions()) {
        if (loop == input_.taskPipelineRoot) scheduleTaskHoists(opTimeIndex);
        loopEntries_[loop] = opTimeIndex;
        assignForEntryTimeline_(loop, opTimeIndex);
      }
      if (stage.isAfterAllRegions()) assignForExitTimeline_(op, opTimeIndex);
    } else if (stage.isAfterAllRegions() && !hoistedOps_.contains(op)) {
      assignOpTimeline_(op, opTimeIndex);
    }
  };
  for (Operation &op : input_.func.getBody().front()) {
    if (isa<func::ReturnOp>(op)) break;
    op.walk(schedule);
  }
  return opTimeIndex;
}

void MemoryPeakEstimator::computeBufferLifetimes(int64_t lastOpTime) {
  for (int64_t index : TimelineOpIndexList) {
    const auto &rec = perOpList_[index];
    if (rec.opType != kOpTypeScfFor) assignInputBufferFreeTime_(rec, rec.opTimeIndex);
  }
  extendLoopInvariantLifetimes_(lastOpTime);

  for (int64_t index : TimelineOpIndexList) {
    OpRecord &opRecord = perOpList_[index];
    for (int64_t inputIndex : opRecord.inputBufferIndexes) {
      if (bufferInfoList_[inputIndex].freeTime == opRecord.opTimeIndex) {
        opRecord.killedBufferIndexes.push_back(inputIndex);
      }
    }
  }
}

// Mirrors HIVM VSelOp::allocExtraBuffersIfPossible() for tiled arith.select.
static int64_t getExtraBufferSizeBitsForArithSelect(arith::SelectOp selectOp) {
  const bool src0ScalarType = selectOp.getTrueValue().getType().isIntOrFloat();
  const bool src1ScalarType = selectOp.getFalseValue().getType().isIntOrFloat();
  const Type condType = getElementTypeOrSelf(selectOp.getCondition().getType());
  const Type srcType = getElementTypeOrSelf(selectOp.getTrueValue().getType());
  const unsigned srcBitWidth = srcType.getIntOrFloatBitWidth();

  if (srcType.isInteger(kInt64BitWidth) && (condType.isInteger(kInt1BitWidth) || src0ScalarType || src1ScalarType)) {
    return 0;
  }

  // VSel uses INTR_BYTES_PER_REPEAT / resWidth with resWidth in bits (256-bit vector block).
  const int64_t numElemsPerStride = kVectorBlockSizeBit / static_cast<int64_t>(srcBitWidth);

  if (!srcType.isInteger(kInt64BitWidth)) {
    int64_t buffSize = numElemsPerStride;
    if (src0ScalarType) {
      buffSize += numElemsPerStride;
    }
    if (src1ScalarType) {
      buffSize += numElemsPerStride;
    }
    return buffSize * static_cast<int64_t>(srcBitWidth);
  }

  // Mirrors VSelOp::getExtraBufferSize() for i64 vector condition + vector src.
  return numElemsPerStride * static_cast<int64_t>(srcBitWidth);
}

static bool isPromotedScalarSelect(arith::SelectOp select, const BufferInfo &output) {
  Type type = select.getType();
  return (type.isF32() || type.isInteger(32)) &&
         isa_and_nonnull<arith::CmpIOp, arith::CmpFOp>(select.getCondition().getDefiningOp()) &&
         isConstantSsaValue(select.getTrueValue()) != isConstantSsaValue(select.getFalseValue()) &&
         positiveDimLoopIndicesPrefix(output.dimLoopIndices).size() == 1;
}

// An FP predicate without a single-instruction inverse leaves the literal
// on the true branch after NormalizeTileRank folds the inverted mask. This uses TSEL even on A5.
static bool needsTrueLiteralTile(arith::SelectOp select) {
  auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
  return cmp && isConstantSsaValue(select.getTrueValue()) &&
         !(cmp.getLhs().getType().isF32() && akg::pto::inverseSelectPredicate(cmp.getPredicate()));
}

void MemoryPeakEstimator::modelSelectBuffer(OpRecord &opRecord, arith::SelectOp selectOp) {
  if (input_.enablePto && opRecord.outputBufferIndex >= 0) {
    const auto &output = bufferInfoList_[opRecord.outputBufferIndex];
    if (output.dimLoopIndices.size() == 1) {
      for (Value branch : {selectOp.getTrueValue(), selectOp.getFalseValue()}) {
        auto input = bufferInfoIndexMap_.find(branch);
        if (!isConstantSsaValue(branch) && input != bufferInfoIndexMap_.end() &&
            bufferInfoList_[input->second].dimLoopIndices.empty()) {
          // The singleton column pads the row axis of the broadcast carrier.
          opRecord.extraBufferSizes.push_back(totalBitsfromBuffer(output) *
                                              akg::pto::allocationUnit(output.elementType));
        }
      }
    }
    if (input_.ptoArch != PtoArch::Unknown && isPromotedScalarSelect(selectOp, output)) {
      // The Vec planner places the TSEL literal at its use once main/tail sizes are known.
      opRecord.selectLiteralTile = input_.ptoArch == PtoArch::Vector;
      if (input_.ptoArch == PtoArch::Register) {
        opRecord.scalarSelectScratch = !needsTrueLiteralTile(selectOp);
        if (!opRecord.scalarSelectScratch) opRecord.extraBufferSizes.push_back(output.totalBufferSize);
      }
      opRecord.extraBufferSizes.push_back((opRecord.selectLiteralTile ? 2 : 1) * kVectorBlockSizeBit);
      return;
    }
  }
  const int64_t selectExtraBits = getExtraBufferSizeBitsForArithSelect(selectOp);
  if (selectExtraBits > 0) {
    opRecord.extraBufferSizes.push_back(selectExtraBits);
  }
}

static llvm::SmallDenseSet<int64_t, kSmallVectorSizeFour> inputDimLoopIndexSet(ArrayRef<int64_t> inputDimLoopIndices) {
  llvm::SmallDenseSet<int64_t, kSmallVectorSizeFour> inputLoops;
  for (int64_t loopIdx : inputDimLoopIndices) {
    if (loopIdx > 0) {
      inputLoops.insert(loopIdx);
    }
  }
  return inputLoops;
}

static bool storeBroadcastsOnLastAxis(ArrayRef<int64_t> storeDimLoopIndices, ArrayRef<int64_t> inputDimLoopIndices) {
  if (storeDimLoopIndices.empty()) {
    return false;
  }
  const llvm::SmallDenseSet<int64_t, kSmallVectorSizeFour> inputLoops = inputDimLoopIndexSet(inputDimLoopIndices);
  const int64_t lastLoop = storeDimLoopIndices.back();
  return lastLoop > 0 && !inputLoops.contains(lastLoop);
}

static int64_t computeStoreBroadcastExtraBits(ArrayRef<int64_t> storeDimLoopIndices,
                                              ArrayRef<int64_t> inputDimLoopIndices, Type elementType,
                                              const LoopTileContext &loopTileCtx) {
  SmallVector<int64_t, kSmallVectorSizeFour> bounds;
  bounds.reserve(storeDimLoopIndices.size());
  std::transform(storeDimLoopIndices.begin(), storeDimLoopIndices.end(), std::back_inserter(bounds),
                 [&loopTileCtx](int64_t loopIdx) {
                   return DimLoopIndexToBound(loopIdx, loopTileCtx.orderedForOps, loopTileCtx.tileUpperBoundPerLoop);
                 });
  if (storeBroadcastsOnLastAxis(storeDimLoopIndices, inputDimLoopIndices) && !bounds.empty()) {
    int64_t &lastBound = bounds.back();
    const int64_t alignElems = lastAxis32ByteAlignElems(elementType);
    lastBound = ceilFactor(lastBound, alignElems);
  }
  return totalBitsFromShape(bounds, elementType, loopTileCtx.alignBufferSizeTo256Bits);
}

static bool storeTargetHasBroadcastDimLoopIndices(ArrayRef<int64_t> storeDimLoopIndices,
                                                  ArrayRef<int64_t> inputDimLoopIndices) {
  const llvm::SmallDenseSet<int64_t, kSmallVectorSizeFour> inputLoops = inputDimLoopIndexSet(inputDimLoopIndices);
  for (int64_t loopIdx : storeDimLoopIndices) {
    if (loopIdx > 0 && !inputLoops.contains(loopIdx)) {
      return true;
    }
  }
  return false;
}

int64_t MemoryPeakEstimator::scaledBufferBitsForStoreBroadcastChain_(const BufferInfo &info) const {
  return totalBitsfromBuffer(info);
}

void MemoryPeakEstimator::replaceExtraBufferSizesMatching_(int64_t oldSize, int64_t newSize) {
  if (oldSize <= 0 || oldSize == newSize) {
    return;
  }
  for (OpRecord &rec : perOpList_) {
    std::replace_if(
      rec.extraBufferSizes.begin(), rec.extraBufferSizes.end(),
      [oldSize](int64_t extraBits) { return extraBits == oldSize; }, newSize);
  }
}

void MemoryPeakEstimator::propagateStoreBroadcastInputChainResize_(int64_t startBufIdx) {
  llvm::SmallDenseSet<int64_t> visited;
  SmallVector<int64_t, kSmallVectorSizeEight> worklist;
  worklist.push_back(startBufIdx);
  while (!worklist.empty()) {
    const int64_t bufIdx = worklist.pop_back_val();
    if (!visited.insert(bufIdx).second) {
      continue;
    }
    if (bufIdx < 0 || bufIdx >= static_cast<int64_t>(bufferInfoList_.size())) {
      continue;
    }
    BufferInfo &info = bufferInfoList_[static_cast<size_t>(bufIdx)];
    const int64_t oldSize = info.totalBufferSize;
    const int64_t newSize = scaledBufferBitsForStoreBroadcastChain_(info);
    if (newSize != oldSize) {
      replaceExtraBufferSizesMatching_(oldSize, newSize);
      info.totalBufferSize = newSize;
    }
    if (info.OriginOpRecordIndex < 0 || info.OriginOpRecordIndex >= static_cast<int64_t>(perOpList_.size())) {
      continue;
    }
    const OpRecord &originRec = perOpList_[static_cast<size_t>(info.OriginOpRecordIndex)];
    std::copy(originRec.inputBufferIndexes.begin(), originRec.inputBufferIndexes.end(), std::back_inserter(worklist));
  }
}

void MemoryPeakEstimator::modelStoreAndBroadcastBuffers() {
  llvm::DenseMap<Value, int64_t> valueAlignments;
  for (int64_t index : TimelineOpIndexList) {
    OpRecord &opRecord = perOpList_[index];
    if (opRecord.opType != kOpTypeMemRefStore) {
      if (input_.planVecAllocations) recordArithmeticBroadcasts(opRecord, valueAlignments);
      continue;
    }
    auto storeOp = dyn_cast<memref::StoreOp>(opRecord.sourceOp);
    if (!storeOp) {
      continue;
    }

    const auto memTy = cast<MemRefType>(storeOp.getMemRef().getType());
    if (memTy.getRank() == 0) {
      continue;
    }
    SmallVector<int64_t, kSmallVectorSizeEight> rawStoreDimLoopIndices;
    inferDimLoopIndices(storeOp, memTy.getRank(), forOpToIndex_, rawStoreDimLoopIndices);
    SmallVector<int64_t, kSmallVectorSizeFour> storeDimLoopIndices;
    filterActiveTileDimLoopIndices(rawStoreDimLoopIndices, storeDimLoopIndices, orderedForOps_,
                                   input_.tileUpperBoundPerLoop);

    auto valueIt = bufferInfoIndexMap_.find(storeOp.getValue());
    if (valueIt == bufferInfoIndexMap_.end()) {
      continue;
    }
    BufferInfo &inputInfo = bufferInfoList_[static_cast<size_t>(valueIt->second)];

    SmallVector<int64_t, kSmallVectorSizeFour> forNestingOrder;
    SmallVector<scf::ForOp, kSmallVectorSizeEight> enclosingLoops;
    getEnclosingScfForOps(storeOp, enclosingLoops);
    inferDimLoopIndicesFromForOps_(enclosingLoops, forNestingOrder);

    const bool inputFromLoadOp =
      inputInfo.OriginOpRecordIndex >= 0 &&
      inputInfo.OriginOpRecordIndex < static_cast<int64_t>(perOpList_.size()) &&
      perOpList_[static_cast<size_t>(inputInfo.OriginOpRecordIndex)].opType == kOpTypeMemRefLoad;
    const bool storeAxisOrderMismatch = !storeAxisOrderMatchesForNesting(storeDimLoopIndices, forNestingOrder);

    if (storeAxisOrderMismatch) {
      opRecord.extraBufferSizes.push_back(inputInfo.totalBufferSize);
      opRecord.extraBufferSizes.push_back(inputInfo.totalBufferSize);
      if (!inputFromLoadOp) {
        inputInfo.multiNum = 1;
      }
    }

    if (!storeTargetHasBroadcastDimLoopIndices(storeDimLoopIndices, inputInfo.dimLoopIndices)) {
      continue;
    }

    if (input_.enablePto &&
        recordSingletonBroadcastBuffers(opRecord, valueIt->second, storeDimLoopIndices, valueAlignments)) {
      continue;
    }

    propagateStoreBroadcastInputChainResize_(valueIt->second);

    const LoopTileContext loopTileCtx{orderedForOps_, input_.tileUpperBoundPerLoop, input_.isWholeTiledLoop,
                                      input_.alignBufferSizeTo256Bits};
    const int64_t extraBits = computeStoreBroadcastExtraBits(storeDimLoopIndices, inputInfo.dimLoopIndices,
                                                             storeOp.getValue().getType(), loopTileCtx);
    if (extraBits <= 0) {
      continue;
    }
    const bool broadcastOnLastAxis = storeBroadcastsOnLastAxis(storeDimLoopIndices, inputInfo.dimLoopIndices);
    opRecord.extraBufferSizes.push_back(extraBits);
    if (broadcastOnLastAxis) {
      opRecord.extraBufferSizes.push_back(extraBits);
      if (!inputFromLoadOp) {
        inputInfo.multiNum = 1;
      }
    }
  }
}

// Match VectorToPypto partial reductions with surviving-axis padding.
static ReductionLayout classifyReductionLayout(const OpRecord &rec, const BufferInfo &src) {
  if (rec.opType != kOpTypeArithReduce) return ReductionLayout::Other;
  bool product = isa<arith::MulFOp, arith::MulIOp>(rec.sourceOp);
  if (!product && !isa<arith::AddFOp, arith::AddIOp, arith::MaximumFOp, arith::MaxNumFOp, arith::MinimumFOp,
                       arith::MinNumFOp, arith::MaxSIOp, arith::MaxUIOp, arith::MinSIOp, arith::MinUIOp>(rec.sourceOp))
    return ReductionLayout::Other;
  auto axes = rec.sourceOp->getAttrOfType<ArrayAttr>(kReductionAxesStr);
  if (rec.isVirtualOp && src.dimLoopIndices.size() >= 2 && axes && axes.size() == 1) {
    auto axis = dyn_cast<IntegerAttr>(axes[0]);
    if (axis && (axis.getInt() == 0 || axis.getInt() == static_cast<int64_t>(src.dimLoopIndices.size()) - 1))
      return ReductionLayout::Partial;
  }
  return !product && positiveDimLoopIndicesPrefix(src.dimLoopIndices).size() == 1 ? ReductionLayout::Row
                                                                                  : ReductionLayout::Other;
}

static int64_t bufferAllocationUnit(const BufferInfo &info) {
  // A compare produces a packed mask with its operands' lane geometry.
  // Only explicit BOOL tiles seed a byte-per-lane allocation constraint.
  if (info.originalValue && isa_and_nonnull<arith::CmpFOp, arith::CmpIOp>(info.originalValue.getDefiningOp())) {
    return 1;
  }
  return akg::pto::allocationUnit(info.elementType);
}

static bool setPtoDimAlignment(BufferInfo &info, size_t axis, int64_t unit) {
  bool changed = info.ptoDimAlignElems.empty();
  if (changed) {
    info.ptoDimAlignElems.assign(info.dimLoopIndices.size(), 1);
    info.ptoDimAlignElems.back() = bufferAllocationUnit(info);
  }
  int64_t &current = info.ptoDimAlignElems[axis];
  changed |= current < unit;
  current = std::max(current, unit);
  return changed;
}

// Loop IDs identify corresponding axes across casts, broadcasts and reduced
// results. Never copy a rank position onto a different logical axis.
static bool mergePtoDimAlignment(const BufferInfo &src, BufferInfo &dst) {
  if (dst.scalarAlignment && src.scalarAlignment > dst.scalarAlignment) {
    dst.scalarAlignment = src.scalarAlignment;
    return true;
  }
  // Scalar loop carries and constants use the existing broadcast model; they
  // are not allocation-preserving SSA tiles in VectorToPypto.
  if (dst.isScalar ||
      (dst.originalValue && (isa<BlockArgument>(dst.originalValue) || isConstantSsaValue(dst.originalValue))))
    return false;
  bool changed = false;
  for (auto [axis, unit] : llvm::enumerate(src.ptoDimAlignElems)) {
    const int64_t loop = src.dimLoopIndices[axis];
    if (loop <= 0 || unit <= 1) continue;
    auto it = llvm::find(dst.dimLoopIndices, loop);
    if (it != dst.dimLoopIndices.end()) {
      changed |= setPtoDimAlignment(dst, std::distance(dst.dimLoopIndices.begin(), it), unit);
    }
  }
  return changed;
}

// Scalar arith/math forms that become allocation-preserving PTO tile ops.
// Reductions themselves are connected separately on their surviving axes.
static bool isAllocationPreservingOp(Operation *op) {
  return isa<arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp, arith::MulFOp, arith::MulIOp, arith::DivFOp,
             arith::DivSIOp, arith::DivUIOp, arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp,
             arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp, arith::AndIOp, arith::OrIOp,
             arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp, arith::NegFOp, arith::ExtFOp,
             arith::TruncFOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::SIToFPOp, arith::UIToFPOp,
             arith::FPToSIOp, arith::FPToUIOp, arith::SelectOp, arith::CmpFOp, arith::CmpIOp, math::AbsFOp, math::ExpOp,
             math::LogOp, math::SqrtOp, math::RsqrtOp, math::SinOp, math::CosOp, math::RoundOp, math::FloorOp,
             math::CeilOp>(op);
}

static bool keepsPtoOperandAllocation(const OpRecord &rec) {
  if (rec.sourceOp->hasAttr(kReductionAxesStr) && (!rec.isVirtualOp || rec.VirtualIndex != 0)) return false;
  return rec.ptoXorTempTiles || isAllocationPreservingOp(rec.sourceOp);
}

// An allocation-preserving cast inherits the element extent of its source
// tile, even when the element width changes.
static int64_t getValueAlignment(Value value, llvm::DenseMap<Value, int64_t> &alignments, bool followLoopCarries) {
  auto [known, inserted] = alignments.try_emplace(value, 0);
  if (!inserted) {
    return known->second;
  }
  if (!isa<IntegerType, FloatType>(value.getType()) || isConstantSsaValue(value)) {
    return 0;
  }
  Operation *op = value.getDefiningOp();
  int64_t alignment = 0;
  if (op && (isa<memref::LoadOp>(op) || op->hasAttr(kReductionAxesStr))) {
    alignment = akg::pto::allocationUnit(value.getType());
  } else if (op && isAllocationPreservingOp(op)) {
    for (Value input : op->getOperands()) {
      alignment = std::max(alignment, getValueAlignment(input, alignments, followLoopCarries));
    }
  } else if (followLoopCarries) {
    // A row-reduction result keeps its padded tile when it flows through the
    // enclosing reduction loop result to the next sibling loop's broadcast.
    if (auto loop = dyn_cast_or_null<scf::ForOp>(op)) {
      const auto slot = cast<OpResult>(value).getResultNumber();
      Value yielded = loop.getBody()->getTerminator()->getOperand(slot);
      alignment = std::max(getValueAlignment(yielded, alignments, true),
                           getValueAlignment(loop.getInitArgs()[slot], alignments, true));
    } else if (auto arg = dyn_cast<BlockArgument>(value)) {
      auto forOp = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
      if (forOp && arg.getArgNumber() > 0) {
        alignment = getValueAlignment(forOp.getInitArgs()[arg.getArgNumber() - 1], alignments, true);
      }
    }
  }
  alignments[value] = alignment;
  return alignment;
}

LoopTileBounds MemoryPeakEstimator::getLoopTile(scf::ForOp loop) const {
  auto axis = forOpToIndex_.lookup(loop);
  return computeLoopTile(loop, DimLoopIndexToBound(axis, orderedForOps_, input_.tileUpperBoundPerLoop),
                         input_.outerTileSizePerLoop.lookup(loop));
}

scf::ForOp MemoryPeakEstimator::findEnclosingAxisLoop(Operation *op, int64_t axis, scf::ForOp fallback) const {
  for (auto loop = op->getParentOfType<scf::ForOp>(); loop; loop = loop->getParentOfType<scf::ForOp>()) {
    // Equivalent loop ranges share a shape index. Their tails and liveness
    // still belong to the original lexical loops.
    if (forOpToIndex_.lookup(loop) == axis) {
      return loop;
    }
  }
  return fallback;
}

static int64_t alignedColumnUnit(const BufferInfo &info, int64_t unit) {
  return info.ptoDimAlignElems.empty() ? unit : std::max(unit, info.ptoDimAlignElems.front());
}

scf::ForOp MemoryPeakEstimator::broadcastHoistLoop(scf::ForOp loop, Value source) const {
  scf::ForOp hoist;
  for (auto parent = loop; parent; parent = parent->getParentOfType<scf::ForOp>()) {
    if (!input_.unitParallelLoops.contains(parent)) hoist = parent;
  }
  Operation *def = source.getDefiningOp();
  if (!def || (hoist && hoist->isAncestor(def) && !hoistedOps_.contains(def))) hoist = {};
  return hoist;
}

void MemoryPeakEstimator::recordExpansion(BroadcastKey key, AllocationTime use, scf::ForOp hoist,
                                          int64_t bitsPerColumn) {
  auto [scope, sourceIndex, valid, bits] = key;
  auto pair = broadcastExpansions_.end();
  for (Block *dom = scope; dom && pair == broadcastExpansions_.end(); dom = dom->getParentOp()->getBlock()) {
    pair = broadcastExpansions_.find({dom, sourceIndex, valid, bits});
    if (dom == &input_.func.getBody().front()) break;
  }
  bool inserted = pair == broadcastExpansions_.end();
  if (inserted) pair = broadcastExpansions_.try_emplace(key, allocationPlan_.buffers.size()).first;
  AllocationTime expand = use;
  if (hoist) {
    // A kernel-invariant expansion can still be shared across both stages.
    auto source = bufferInfoList_[sourceIndex].originalValue;
    bool shared = hoist == input_.taskPipelineRoot && !taskHoists_.contains(source.getDefiningOp());
    int64_t entry = shared ? pipelineEntry_ : loopEntries_.lookup(hoist);
    expand = {entry, -2, hoistedCounts_[hoist], 0};
  }
  --expand.back();
  AllocationTime zero = expand;
  --zero.back();
  if (inserted) {
    if (hoist) ++hoistedCounts_[hoist];
    allocationPlan_.buffers.push_back({bits, zero, expand});
    allocationPlan_.buffers.push_back({bits, expand, use, {{sourceIndex, false}}});
    allocationPlan_.buffers.back().bitsPerColumn = bitsPerColumn;
  }
  auto &sourceRoot = allocationPlan_.root({sourceIndex, false});
  auto &carrier = allocationPlan_.buffers[pair->second];
  auto &expanded = allocationPlan_.buffers[pair->second + 1];
  if (zero < carrier.definition) {
    carrier.definition = zero;
    carrier.lastUse = expand;
    expanded.definition = expand;
  }
  sourceRoot.lastUse = std::max(sourceRoot.lastUse, expanded.definition);
  if (hoist) use = std::max(use, allocationTime(loopExitTime(hoist)));
  expanded.lastUse = std::max(expanded.lastUse, use);
}

static bool isSingletonBroadcast(const BufferInfo &source, ArrayRef<int64_t> axes, size_t numLoops) {
  return axes.size() == 1 && positiveDimLoopIndicesPrefix(source.dimLoopIndices).empty() && source.originalValue &&
         axes.front() > 0 && axes.front() <= static_cast<int64_t>(numLoops);
}

// Mirror PyptoAlignShape::canKeepSingleRow for a statically singleton coefficient.
// Only the coefficient column needs storage rows beyond its one valid row.
static bool isSingleRowCoefficient(Value source) {
  SmallVector<Value> pending{source};
  llvm::SmallPtrSet<Operation *, 8> seen;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    auto *op = value.getDefiningOp();
    if (!op) return false;
    if (!seen.insert(op).second || isa<memref::LoadOp, arith::ConstantOp>(op)) continue;
    if (!isAllocationPreservingOp(op) || op->hasAttr(kReductionAxesStr)) return false;
    llvm::append_range(pending, op->getOperands());
  }
  return true;
}

static Block *broadcastScope(scf::ForOp loop, scf::ForOp hoist, const LoopTileBounds &tile, bool peeled) {
  if (hoist) return hoist->getBlock();
  // A single full iteration of a peeled reduction is folded into its parent.
  const bool folded = tile.mainIterations == 1 && loop.getNumRegionIterArgs() != 0;
  return peeled || folded ? loop->getBlock() : loop.getBody();
}

bool MemoryPeakEstimator::recordSingletonBroadcastBuffers(OpRecord &consumer, int64_t sourceIndex,
                                                          ArrayRef<int64_t> axes,
                                                          llvm::DenseMap<Value, int64_t> &alignments) {
  const BufferInfo &source = bufferInfoList_[sourceIndex];
  if (!isSingletonBroadcast(source, axes, orderedForOps_.size())) return false;
  const int64_t rows =
    input_.planVecAllocations ? source.scalarAlignment : getValueAlignment(source.originalValue, alignments, false);
  if (rows == 0) return false;
  const int64_t axis = axes.front();
  scf::ForOp loop = findEnclosingAxisLoop(consumer.sourceOp, axis, orderedForOps_[axis - 1]);
  const auto tile = getLoopTile(loop);
  const int64_t width = tile.width;
  int64_t unit = akg::pto::allocationUnit(source.elementType);
  if (input_.planVecAllocations && consumer.outputBufferIndex >= 0) {
    unit = alignedColumnUnit(bufferInfoList_[consumer.outputBufferIndex], unit);
  }
  const bool singleRow = input_.planVecAllocations && isSingleRowCoefficient(source.originalValue);
  auto expandedRows = [&](int64_t columns) { return singleRow && columns > 1 ? int64_t{1} : rows; };
  auto expandedBits = [&](int64_t columns) {
    return totalBitsFromShape({expandedRows(columns), ceilFactor(columns, unit)}, source.elementType, false);
  };
  if (!input_.planVecAllocations) {
    consumer.extraBufferSizes.push_back(expandedBits(width));
    return true;
  }
  const int64_t tail = tile.tail;
  int64_t &previous = bufferInfoList_[sourceIndex].broadcastUnit;
  if (previous && previous != unit) mixedBroadcastUnits_ = true;
  previous = unit;
  consumer.expandedInputs.push_back(sourceIndex);
  scf::ForOp hoist = broadcastHoistLoop(loop, source.originalValue);
  for (bool peeled : {false, true}) {
    const int64_t valid = peeled ? tail : width;
    if (!valid) continue;
    const auto bits = expandedBits(valid);
    Block *scope = broadcastScope(loop, hoist, tile, peeled);
    AllocationTime use =
      peeled ? AllocationTime{loopExitTime(loop), -1, consumer.opTimeIndex, 0} : allocationTime(consumer.opTimeIndex);
    recordExpansion({scope, sourceIndex, valid, bits}, use, hoist,
                    peeled ? 0 : totalBitsFromShape({expandedRows(valid)}, source.elementType, false));
  }
  return true;
}

// VectorToPypto broadcasts the numeric lhs of a singleton comparison and
// rebuilds the packed predicate at the select width. The Vec targets disable
// CmpFIntToFPConst, so a cast on the lhs also determines the broadcast dtype.
static Value singletonMaskInput(Value condition) {
  Operation *cmp = condition.getDefiningOp();
  if (!isa_and_nonnull<arith::CmpIOp, arith::CmpFOp>(cmp) || !isConstantSsaValue(cmp->getOperand(1))) return {};
  return cmp->getOperand(0);
}

void MemoryPeakEstimator::recordArithmeticBroadcasts(OpRecord &rec, llvm::DenseMap<Value, int64_t> &alignments) {
  if (rec.isVirtualOp || rec.outputBufferIndex < 0 || !rec.sourceOp || !keepsPtoOperandAllocation(rec)) return;
  const auto axes = positiveDimLoopIndicesPrefix(bufferInfoList_[rec.outputBufferIndex].dimLoopIndices);
  auto select = dyn_cast<arith::SelectOp>(rec.sourceOp);
  for (int64_t input : rec.inputBufferIndexes) {
    if (select && select.getCondition() == bufferInfoList_[input].originalValue) {
      if (!positiveDimLoopIndicesPrefix(bufferInfoList_[input].dimLoopIndices).empty()) continue;
      auto lhs = bufferInfoIndexMap_.find(singletonMaskInput(select.getCondition()));
      if (lhs == bufferInfoIndexMap_.end()) continue;
      input = lhs->second;
    }
    recordSingletonBroadcastBuffers(rec, input, axes, alignments);
  }
}

void MemoryPeakEstimator::markPtoReductionPadding(const OpRecord &rec, SmallVectorImpl<int64_t> &worklist) {
  auto &src = bufferInfoList_[rec.inputBufferIndexes.front()];
  auto &dst = bufferInfoList_[rec.outputBufferIndex];
  const int64_t unit = akg::pto::allocationUnit(dst.elementType);
  auto axes = rec.sourceOp->getAttrOfType<ArrayAttr>(kReductionAxesStr);
  const int64_t folded = cast<IntegerAttr>(axes[0]).getInt();
  for (size_t axis = 0; axis < src.dimLoopIndices.size(); ++axis) {
    if (static_cast<int64_t>(axis) != folded) setPtoDimAlignment(src, axis, unit);
  }
  mergePtoDimAlignment(src, dst);
  worklist.push_back(src.Index);
  worklist.push_back(dst.Index);
}

// Match the 2D or trailing-pair N-dimensional transpose in FlattenTileNdTo2D.
// Accesses may omit enclosing batch loops, but must keep the same tile axes.
static void markPtoTransposeAxes(BufferInfo &info, ArrayRef<int64_t> targetOrder, SmallVectorImpl<int64_t> &worklist) {
  ArrayRef<int64_t> sourceOrder = info.dimLoopIndices;
  if (info.isScalar || sourceOrder.size() < 2 || llvm::any_of(sourceOrder, [](int64_t axis) { return axis <= 0; }))
    return;
  SmallVector<int64_t> projectedOrder;
  llvm::copy_if(targetOrder, std::back_inserter(projectedOrder),
                [sourceOrder](int64_t axis) { return llvm::is_contained(sourceOrder, axis); });
  if (projectedOrder.size() != sourceOrder.size()) return;
  std::swap(projectedOrder[projectedOrder.size() - 2], projectedOrder.back());
  if (ArrayRef<int64_t>(projectedOrder) != sourceOrder) return;
  // Source columns become destination rows; source rows become destination
  // columns. Both physical extents must satisfy the contiguous-axis byte grid.
  const int64_t unit = bufferAllocationUnit(info);
  setPtoDimAlignment(info, sourceOrder.size() - 2, unit);
  setPtoDimAlignment(info, sourceOrder.size() - 1, unit);
  worklist.push_back(info.Index);
}

void MemoryPeakEstimator::markPtoTransposePadding(const OpRecord &rec, SmallVectorImpl<int64_t> &worklist) {
  if (rec.isVirtualOp || !rec.sourceOp) return;
  if (isa<memref::LoadOp>(rec.sourceOp)) {
    if (rec.outputBufferIndex < 0) return;
    SmallVector<int64_t, kSmallVectorSizeFour> order;
    inferEnclosingDimLoopIndices_(rec.sourceOp, order);
    markPtoTransposeAxes(bufferInfoList_[rec.outputBufferIndex], order, worklist);
    return;
  }
  if (auto store = dyn_cast<memref::StoreOp>(rec.sourceOp)) {
    auto input = bufferInfoIndexMap_.find(store.getValue());
    if (input == bufferInfoIndexMap_.end()) return;
    SmallVector<int64_t, kSmallVectorSizeEight> order;
    inferDimLoopIndices(store, store.getMemRefType().getRank(), forOpToIndex_, order);
    markPtoTransposeAxes(bufferInfoList_[input->second], order, worklist);
    return;
  }
  if (rec.outputBufferIndex < 0 || !keepsPtoOperandAllocation(rec)) return;
  const auto &order = bufferInfoList_[rec.outputBufferIndex].dimLoopIndices;
  for (int64_t input : rec.inputBufferIndexes) {
    markPtoTransposeAxes(bufferInfoList_[input], order, worklist);
  }
}

void MemoryPeakEstimator::seedVecAlignments(SmallVectorImpl<int64_t> &worklist) {
  llvm::DenseMap<Value, int64_t> alignments;
  for (BufferInfo &info : bufferInfoList_) {
    if (!info.originalValue) continue;
    const auto axes = positiveDimLoopIndicesPrefix(info.dimLoopIndices);
    if (axes.empty()) {
      info.scalarAlignment = getValueAlignment(info.originalValue, alignments, true);
      if (info.scalarAlignment) worklist.push_back(info.Index);
    }
    if (axes.size() != 1) continue;
    Operation *op = info.originalValue.getDefiningOp();
    if (op && (isa<memref::LoadOp>(op) || isCastLikeElementTypeChangingOp(op))) {
      setPtoDimAlignment(info, 0, bufferAllocationUnit(info));
      worklist.push_back(info.Index);
    }
  }
}

void MemoryPeakEstimator::connectPaddingOperands(OpRecord &rec, SmallVectorImpl<SmallVector<int64_t>> &edges,
                                                 SmallVectorImpl<int64_t> &worklist) {
  if (rec.ptoXorTempTiles) {
    auto &output = bufferInfoList_[rec.outputBufferIndex];
    setPtoDimAlignment(output, output.dimLoopIndices.size() - 1, bufferAllocationUnit(output));
    worklist.push_back(output.Index);
  }
  markPtoTransposePadding(rec, worklist);
  if (rec.outputBufferIndex < 0 || !rec.sourceOp) return;
  if (rec.opType == kOpTypeArithReduce)
    rec.reductionLayout = classifyReductionLayout(rec, bufferInfoList_[rec.inputBufferIndexes.front()]);
  const bool reduction = rec.reductionLayout == ReductionLayout::Partial;
  if (reduction) markPtoReductionPadding(rec, worklist);
  if (!reduction && !keepsPtoOperandAllocation(rec)) return;
  auto &output = bufferInfoList_[rec.outputBufferIndex];
  const auto outputDims = positiveDimLoopIndicesPrefix(output.dimLoopIndices);
  if (outputDims.size() == 2 && llvm::any_of(rec.inputBufferIndexes, [&](int64_t input) {
        const auto &source = bufferInfoList_[input];
        return source.originalValue && !isConstantSsaValue(source.originalValue) &&
               positiveDimLoopIndicesPrefix(source.dimLoopIndices).size() < outputDims.size();
      })) {
    // The 2D expand carrier and its consumers have the same physical row grid.
    setPtoDimAlignment(output, 0, bufferAllocationUnit(output));
    worklist.push_back(output.Index);
  }
  for (int64_t input : rec.inputBufferIndexes) {
    if (input == rec.outputBufferIndex) continue;
    if (output.scalarAlignment && bufferInfoList_[input].scalarAlignment &&
        (reduction || isa<arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(rec.sourceOp)))
      continue;
    edges[input].push_back(rec.outputBufferIndex);
    edges[rec.outputBufferIndex].push_back(input);
  }
}

// Allocation-preserving operations inherit bounds in both directions: a cast
// can require a wider allocation, and sibling operands must agree on extents.
// Merge per-axis requirements to a fixed point; compute bits only afterwards.
void MemoryPeakEstimator::propagatePtoDimPadding() {
  SmallVector<SmallVector<int64_t>> edges(bufferInfoList_.size());
  SmallVector<int64_t> worklist;
  if (input_.planVecAllocations) seedVecAlignments(worklist);
  for (OpRecord &rec : perOpList_) connectPaddingOperands(rec, edges, worklist);
  while (!worklist.empty()) {
    const int64_t index = worklist.pop_back_val();
    for (int64_t next : edges[index]) {
      if (mergePtoDimAlignment(bufferInfoList_[index], bufferInfoList_[next])) worklist.push_back(next);
    }
  }
  for (BufferInfo &info : bufferInfoList_) {
    if (!info.ptoDimAlignElems.empty()) info.totalBufferSize = totalBitsfromBuffer(info);
  }
}

static int64_t rowOperandBits(int64_t width, const BufferInfo &source) {
  const int64_t unit = akg::pto::allocationUnit(source.elementType);
  const int64_t columns = alignedColumnUnit(source, unit);
  return totalBitsFromShape({unit, ceilFactor(width, columns)}, source.elementType, false);
}

void MemoryPeakEstimator::modelReductionBuffer(OpRecord &opRecord) {
  const auto &source = bufferInfoList_[opRecord.inputBufferIndexes.front()];
  // VectorToPypto creates a full input-shaped scratch tile for every
  // partial reduction, even when all extents were already aligned.
  if (opRecord.reductionLayout == ReductionLayout::Partial) {
    opRecord.extraBufferSizes.push_back(totalBitsfromBuffer(source));
    return;
  }
  Operation *originOp = opRecord.sourceOp;

  const auto &inputDimLoopIndices = source.dimLoopIndices;
  if (opRecord.reductionLayout == ReductionLayout::Row) {
    const auto axis = inputDimLoopIndices.front();
    if (input_.planVecAllocations) {
      rowReductions_[opRecord.Index] = findEnclosingAxisLoop(originOp, axis, orderedForOps_[axis - 1]);
    } else {
      const int64_t width = DimLoopIndexToBound(axis, orderedForOps_, input_.tileUpperBoundPerLoop);
      opRecord.extraBufferSizes.push_back(2 * rowOperandBits(width, source));
    }
    return;
  }
  SmallVector<int64_t, kSmallVectorSizeFour> loopAxes;
  auto arr = originOp->getAttrOfType<ArrayAttr>(kReductionAxesStr);
  for (Attribute a : arr) {
    if (auto ia = dyn_cast<IntegerAttr>(a)) {
      loopAxes.push_back(ia.getInt());
    }
  }
  SmallVector<int64_t, kSmallVectorSizeFour> inputShape;
  DimLoopIndicesToShape(inputDimLoopIndices, inputShape);
  int64_t srcAllocElems = std::accumulate(inputShape.begin(), inputShape.end(), int64_t(1), std::multiplies<int64_t>());
  RankedTensorType effTy = RankedTensorType::get(inputShape, source.elementType);
  int64_t extraBufferElems = getExtraBufferSizeForReduceOp(loopAxes, effTy, srcAllocElems, reduceKindFromOp(originOp));
  if (static_cast<int64_t>(loopAxes.size()) == static_cast<int64_t>(inputShape.size()) && !inputShape.empty()) {
    extraBufferElems *= static_cast<int64_t>(inputShape.size());
  }
  int64_t elementBitWidth = static_cast<int64_t>(getElementTypeOrSelf(source.elementType).getIntOrFloatBitWidth());
  opRecord.extraBufferSizes.push_back(extraBufferElems * elementBitWidth);
}

void MemoryPeakEstimator::modelLoadBuffer(OpRecord &rec, BufferInfo &output) {
  auto load = dyn_cast<memref::LoadOp>(rec.sourceOp);
  auto type = load ? dyn_cast<MemRefType>(load.getMemRef().getType()) : MemRefType();
  if (!type || type.getRank() == 0) return;
  SmallVector<int64_t, kSmallVectorSizeFour> order;
  inferEnclosingDimLoopIndices_(load, order);
  if (memrefActiveDimOrderMatchesLoopNesting(load, type.getRank(), forOpToIndex_, orderedForOps_,
                                             input_.tileUpperBoundPerLoop, order)) {
    if (input_.enableMultibuffer && !hoistedOps_.contains(load)) output.multiNum = MULTI_BUFFER_NUM;
  } else if (output.totalBufferSize > 0) {
    rec.extraBufferSizes.append(2, output.totalBufferSize);
  }
}

void MemoryPeakEstimator::modelOperationBuffers() {
  for (int64_t index : TimelineOpIndexList) {
    OpRecord &rec = perOpList_[index];
    if (rec.opType == kOpTypeArithReduce) {
      modelReductionBuffer(rec);
    } else if (rec.opType == kOpTypeArithSelect) {
      if (auto select = dyn_cast<arith::SelectOp>(rec.sourceOp)) modelSelectBuffer(rec, select);
    } else if (rec.opType == kOpTypeMemRefStore) {
      if (!input_.enableMultibuffer) continue;
      auto value = bufferInfoIndexMap_.find(cast<memref::StoreOp>(rec.sourceOp).getValue());
      if (value != bufferInfoIndexMap_.end() && llvm::is_contained(rec.inputBufferIndexes, value->second)) {
        bufferInfoList_[value->second].multiNum = MULTI_BUFFER_NUM;
      }
    } else if (rec.outputBufferIndex >= 0 && rec.outputBufferIndex < static_cast<int64_t>(bufferInfoList_.size())) {
      auto &output = bufferInfoList_[rec.outputBufferIndex];
      if (rec.opType == kOpTypeArithNegF) {
        rec.extraBufferSizes.push_back(output.totalBufferSize);
      } else if (rec.opType == kOpTypeMemRefLoad) {
        modelLoadBuffer(rec, output);
      }
    }
  }
}

bool MemoryPeakEstimator::hasMismatchedInputDims(Operation *op, bool transpose) const {
  if (!op) return false;
  auto it = perOpIndexMap_.find(op);
  if (it == perOpIndexMap_.end() || it->second < 0 || it->second >= static_cast<int64_t>(perOpList_.size()))
    return false;
  const auto &inputs = perOpList_[it->second].inputBufferIndexes;
  if (inputs.size() < 2) return false;
  int64_t lhs = inputs[0], rhs = inputs[1];
  // A select broadcasts its data branches; its condition is a separate mask.
  if (auto select = dyn_cast<arith::SelectOp>(op); select && !transpose) {
    lhs = findInputBuffer(select.getTrueValue(), inputs, bufferInfoList_);
    rhs = findInputBuffer(select.getFalseValue(), inputs, bufferInfoList_);
  }
  const auto count = static_cast<int64_t>(bufferInfoList_.size());
  if (lhs < 0 || lhs >= count || rhs < 0 || rhs >= count) return false;
  const auto &left = bufferInfoList_[lhs].dimLoopIndices;
  const auto &right = bufferInfoList_[rhs].dimLoopIndices;
  return (!transpose || left.size() == right.size()) && left != right;
}

void MemoryPeakEstimator::recordHoistedLiteral(ArrayRef<const OpRecord *> uses, BufferInfo &info) {
  struct Tail {
    int64_t bits = 0;
    int64_t firstExit = INT64_MAX;
    int64_t lastExit = 0;
    bool needsSlice = false;
  };
  // Sibling loops can share a splat, including its peeled copy when the valid shapes match.
  llvm::DenseMap<std::pair<Block *, int64_t>, Tail> tails;
  int64_t mainBits = 0, lastMainUse = 0;
  for (const auto *rec : uses) {
    auto hoist = broadcastHoistLoop(rec->sourceOp->getParentOfType<scf::ForOp>(), info.originalValue);
    if (!hoist || !retainsLoop(hoist)) continue;
    hasHoistedLiteral_ = true;
    info.allocTime = std::min(info.allocTime, loopEntries_.lookup(hoist));
    auto &main = allocationPlan_.root({info.Index, false});
    main.lastUse = std::max(main.lastUse, allocationTime(loopExitTime(hoist)));
    lastMainUse = std::max(lastMainUse, rec->opTimeIndex);
    if (info.dimLoopIndices.size() != 1 || rec->outputBufferIndex < 0) continue;
    auto axis = findEnclosingAxisLoop(rec->sourceOp, info.dimLoopIndices.front());
    if (!axis) continue;
    const auto &output = bufferInfoList_[rec->outputBufferIndex];
    const int64_t unit = alignedColumnUnit(output, bufferAllocationUnit(info));
    auto bits = [&](int64_t width) { return totalBitsFromShape({ceilFactor(width, unit)}, info.elementType, false); };
    const auto tile = getLoopTile(axis);
    mainBits = std::max(mainBits, bits(tile.width));
    if (!tile.tail) continue;
    auto &tail = tails[{hoist->getBlock(), tile.tail}];
    tail.bits = std::max(tail.bits, bits(tile.tail));
    tail.firstExit = std::min(tail.firstExit, loopExitTime(axis));
    tail.lastExit = std::max(tail.lastExit, loopExitTime(hoist));
    tail.needsSlice |= tile.width % unit != 0 || tile.tail % unit != 0;
  }
  if (mainBits) info.totalBufferSize = mainBits;
  for (const auto &entry : tails) {
    const auto &tail = entry.second;
    // Even aligned splats overlap if a later main loop reads the original after peeling.
    if (!tail.needsSlice && tail.firstExit >= lastMainUse) continue;
    auto start = tail.needsSlice ? allocationTime(info.allocTime) : AllocationTime{tail.firstExit, -1, 0, 0};
    allocationPlan_.buffers.push_back({tail.bits, start, allocationTime(tail.lastExit)});
  }
}

void MemoryPeakEstimator::invalidateFullyInlinedBrcCstBuffers_() {
  for (const auto &[key, brcCstBufIdx] : brcCstBufferMap_) {
    (void)key;
    if (brcCstBufIdx < 0 || brcCstBufIdx >= static_cast<int64_t>(bufferInfoList_.size())) {
      continue;
    }

    bool hasUsage = false;
    bool allUsagesInlineBroadcast = true;
    SmallVector<const OpRecord *, 2> uses;
    for (const OpRecord &rec : perOpList_) {
      if (rec.isVirtualOp || !rec.sourceOp) {
        continue;
      }
      bool usedAsInput = std::any_of(rec.inputBufferIndexes.begin(), rec.inputBufferIndexes.end(),
                                     [brcCstBufIdx](int64_t inputIdx) { return inputIdx == brcCstBufIdx; });
      if (!usedAsInput) {
        continue;
      }
      hasUsage = true;
      // A scalar use does not fold a tile needed by another consumer.
      if (input_.planVecAllocations &&
          isa<arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp, arith::AndIOp, arith::OrIOp>(
            rec.sourceOp)) {
        uses.push_back(&rec);
        allUsagesInlineBroadcast = false;
        continue;
      }
      if (!isKillBrcCst(*this, rec.sourceOp, rec, brcCstBufIdx, bufferInfoList_)) {
        allUsagesInlineBroadcast = false;
        if (!input_.planVecAllocations) break;
      }
    }

    if (!uses.empty()) recordHoistedLiteral(uses, bufferInfoList_[brcCstBufIdx]);
    if (hasUsage && allUsagesInlineBroadcast) {
      bufferInfoList_[static_cast<size_t>(brcCstBufIdx)].isValid = false;
    }
  }
}

void MemoryPeakEstimator::analyzeIntraOpInplace() {
  bufferInfoUnionFind_.clear();
  bufferInfoUnionFind_.growToBufferCount(static_cast<int64_t>(bufferInfoList_.size()));
  for (int64_t i = 0, n = static_cast<int64_t>(bufferInfoList_.size()); i < n; ++i) {
    if (!bufferInfoList_[i].isValid) {
      continue;
    }
    bufferInfoUnionFind_.makeSet(i);
  }

  // Mirrors `MemPlan::GenerateInplaceList`: per timeline op, match gen/kill buffers and union inplace pairs.
  for (int64_t index : TimelineOpIndexList) {
    OpRecord &opRecord = perOpList_[index];
    Operation *op = opRecord.sourceOp;
    if (opRecord.ptoXorTempTiles) continue;

    const llvm::SmallVectorImpl<int64_t> &genIndexes = opRecord.generatedBufferIndexes;
    if (genIndexes.empty()) {
      continue;
    }

    llvm::SmallVector<int64_t, kSmallVectorSizeFour> sortedGenIndexes(genIndexes.begin(), genIndexes.end());
    llvm::sort(sortedGenIndexes, [this](int64_t lhs, int64_t rhs) {
      const int64_t lhsMulti = inplaceChainMaxMultiNum(bufferInfoUnionFind_, bufferInfoList_, lhs);
      const int64_t rhsMulti = inplaceChainMaxMultiNum(bufferInfoUnionFind_, bufferInfoList_, rhs);
      const bool lhsSingleMulti = lhsMulti == 1;
      const bool rhsSingleMulti = rhsMulti == 1;
      if (lhsSingleMulti != rhsSingleMulti) {
        return lhsSingleMulti;
      }
      const int64_t lhsAlloc = inplaceChainEarliestAllocTime(bufferInfoUnionFind_, bufferInfoList_, lhs);
      const int64_t rhsAlloc = inplaceChainEarliestAllocTime(bufferInfoUnionFind_, bufferInfoList_, rhs);
      if (lhsAlloc != rhsAlloc) {
        return lhsAlloc < rhsAlloc;
      }
      return lhs < rhs;
    });

    for (int64_t genIdx : sortedGenIndexes) {
      if (genIdx < 0 || genIdx >= static_cast<int64_t>(bufferInfoList_.size())) {
        continue;
      }
      if (bufferInfoList_[genIdx].ignoreInplace) {
        continue;
      }
      if (isMaterializedCstBufferIndex(genIdx)) {
        continue;
      }
      for (int64_t killIdx : opRecord.killedBufferIndexes) {
        if (bufferInfoList_[killIdx].ignoreInplace) {
          continue;
        }
        if (isMaterializedCstBufferIndex(killIdx) && llvm::is_contained(opRecord.generatedBufferIndexes, killIdx)) {
          continue;
        }
        if (areConditionallyAliased(genIdx, killIdx, conditionalAliasEdges_)) {
          continue;
        }
        if (!canIntraOpInplaceReuse({*this, op, opRecord.opType, opRecord, bufferInfoList_[genIdx],
                                     bufferInfoList_[killIdx], bufferInfoIndexMap_, bufferInfoList_,
                                     bufferInfoUnionFind_})) {
          continue;
        }
        uniteBuffersByTimeline(bufferInfoUnionFind_, bufferInfoList_, killIdx, genIdx);
        break;
      }
    }
  }
}

void MemoryPeakEstimator::analyzeInterOpInplace() {
  // count the earliest alloc、latest free、max footprint of each inplace chain on BufferInfoUnionFind
  inplaceChainSummary_.clear();
  if (bufferInfoUnionFind_.empty()) {
    return;
  }

  for (int64_t i = 0, n = static_cast<int64_t>(bufferInfoList_.size()); i < n; ++i) {
    const BufferInfo &info = bufferInfoList_[i];
    if (!info.isValid) {
      continue;
    }
    const int64_t root = bufferInfoUnionFind_.find(i);
    accumulateBufferIntoChainSummary(inplaceChainSummary_[root], info);
  }

  for (int64_t index : TimelineOpIndexList) {
    const OpRecord &opRecord = perOpList_[index];
    if (opRecord.opTimeIndex < 0 || opRecord.extraBufferSizes.empty()) {
      continue;
    }
    for (unsigned extraSlot = 0; extraSlot < opRecord.extraBufferSizes.size(); ++extraSlot) {
      const int64_t extraBits = opRecord.extraBufferSizes[extraSlot];
      if (extraBits <= 0) {
        continue;
      }
      registerExtraBufferChainSummary(inplaceChainSummary_[extraBufferChainKey(index, extraSlot)], opRecord,
                                      extraBits);
    }
  }

  llvm::SmallVector<ChainPlanningEntry, kSmallVectorSizeEight> planningEntries;
  planningEntries.reserve(inplaceChainSummary_.size());
  for (const auto &entry : inplaceChainSummary_) {
    for (int64_t slot = 0; slot < entry.second.maxMultiNum; ++slot) {
      planningEntries.push_back({entry.first, slot});
    }
  }

  llvm::sort(planningEntries, [this](const ChainPlanningEntry &a, const ChainPlanningEntry &b) {
    return compareChainPlanningEntries(a, b, inplaceChainSummary_);
  });

  for (auto &entry : inplaceChainSummary_) {
    entry.second.slotAllocations.clear();
    entry.second.allocatedStartBits = 0;
    entry.second.allocatedEndBits = 0;
  }

  llvm::SmallVector<PlacedChainInstance, kSmallVectorSizeSixteen> placedInstances;
  placedInstances.reserve(planningEntries.size());
  for (const ChainPlanningEntry &planEntry : planningEntries) {
    placeChainPlanningEntry(planEntry, inplaceChainSummary_, placedInstances);
  }
}

static bool canShareAllocation(const VecAllocation &a, const VecAllocation &b) {
  if (a.exclusive || b.exclusive || (a.stage && b.stage && a.stage != b.stage)) return false;
  return (a.lastUse <= b.definition || b.lastUse <= a.definition) && !llvm::is_contained(a.forbiddenAliases, b.id) &&
         !llvm::is_contained(b.forbiddenAliases, a.id);
}

// The first member fixes a slot's capacity. Earlier members may occupy
// subranges at different offsets when an entire slot cannot be reused.
using AllocationSlot = SmallVector<std::pair<const VecAllocation *, int64_t>, 4>;

static int64_t packVecAllocations(ArrayRef<VecAllocation> allocations, bool allowSubranges) {
  SmallVector<AllocationSlot> slots;
  int64_t highWater = 0;
  for (const VecAllocation &allocation : allocations) {
    auto slot = llvm::find_if(slots, [&](AllocationSlot &members) {
      AddressRanges occupied;
      for (auto [other, offset] : members) {
        if (canShareAllocation(allocation, *other)) continue;
        if (!allowSubranges) return false;
        occupied.emplace_back(offset, offset + other->bits);
      }
      int64_t offset = firstFreeOffset(occupied, allocation.bits, akg::kNpuUbAlignBits);
      if (allocation.bits > members.front().first->bits - offset) return false;
      members.emplace_back(&allocation, offset);
      return true;
    });
    if (slot == slots.end()) {
      slots.push_back({{&allocation, 0}});
      highWater = akg::alignUpInt64(highWater + allocation.bits, akg::kNpuUbAlignBits);
    }
  }
  return highWater;
}

static int64_t computeVecAllocationFootprint(SmallVectorImpl<VecAllocation> &allocations, int64_t vecUbLimitBytes) {
  llvm::stable_sort(allocations, [](const VecAllocation &a, const VecAllocation &b) {
    return a.bits == b.bits ? a.definition < b.definition : a.bits > b.bits;
  });
  const int64_t whole = packVecAllocations(allocations, false);
  if (whole <= vecUbLimitBytes * akg::kNpuBitsPerByte) {
    return whole;
  }
  return std::min(whole, packVecAllocations(allocations, true));
}

// A trailing-axis transfer from a rank-two memref keeps the leading unit
// dimension when its single user is the row reduction.
static bool hasPaddedRowLoad(const OpRecord &rec, scf::ForOp loop) {
  for (Value operand : rec.sourceOp->getOperands()) {
    auto load = operand.getDefiningOp<memref::LoadOp>();
    if (load && operand.hasOneUse() && load.getIndices().size() == 2 &&
        load.getIndices().back() == loop.getInductionVar() && load.getIndices().front() != loop.getInductionVar())
      return true;
  }
  return false;
}

void MemoryPeakEstimator::recordRowReductionBuffers(const OpRecord &rec, scf::ForOp loop) {
  const auto &source = bufferInfoList_[rec.inputBufferIndexes.front()];
  const auto axis = source.dimLoopIndices.front();
  const auto tile = getLoopTile(loop);
  const auto width = tile.width;
  const auto tail = tile.tail;
  const auto exit = std::max(rec.opTimeIndex, loopExitTime(loop));
  const auto unit = akg::pto::allocationUnit(source.elementType);
  const auto resultBits = totalBitsFromShape({unit, 1}, source.elementType, false);
  const auto combine = allocationTime(exit, tail ? 8 : 4);
  const bool paddedLoad = tail && hasPaddedRowLoad(rec, loop);
  if (tail) {
    // The peeled load precedes the main reduction and lives until tail fillpad.
    auto &input = allocationPlan_.root({source.Index, true});
    if (!input.bits) {
      input.bits = totalBitsFromShape({ceilFactor(tail, unit)}, source.elementType, false);
      input.definition = allocationTime(exit);
    }
    if (paddedLoad) {
      input.bits = rowOperandBits(tail, source);
      input.bitsPerColumn = resultBits;
    }
    input.lastUse = std::max(input.lastUse, allocationTime(exit, paddedLoad ? 7 : 6));
  }
  auto &result = allocationPlan_.root({rec.outputBufferIndex, false});
  result.bits = resultBits;
  result.bitsPerColumn = 0;
  result.definition = allocationTime(exit, 3);
  result.lastUse = std::max(result.lastUse, combine);
  const bool whole = input_.isWholeTiledLoop.lookup(orderedForOps_[axis - 1]);
  const int64_t mainColumns = whole ? width : ceilFactor(width, akg::pto::localTileAlignment(source.elementType));
  for (bool peeled : {false, true}) {
    if (peeled && !tail) break;
    const auto columns = peeled ? tail : mainColumns;
    const auto bits = rowOperandBits(columns, source);
    const int step = peeled ? 7 : 3;
    if (!peeled || !paddedLoad) {
      allocationPlan_.buffers.push_back({bits, allocationTime(exit, step - 2), allocationTime(exit, step + 1)});
      if (!peeled) allocationPlan_.buffers.back().bitsPerColumn = resultBits;
    }
    allocationPlan_.buffers.push_back({bits, allocationTime(exit, step - 1), allocationTime(exit, step + 1)});
    if (!peeled) allocationPlan_.buffers.back().bitsPerColumn = resultBits;
    if (peeled) allocationPlan_.buffers.push_back({resultBits, allocationTime(exit, step), combine});
  }
}

void MemoryPeakEstimator::recordReductionSeed(scf::ForOp loop, BlockArgument arg, const BufferInfo &info,
                                              int64_t entry) {
  const int64_t width = input_.tileUpperBoundPerLoop.lookup(loop);
  if (width <= 1 || positiveDimLoopIndicesPrefix(info.dimLoopIndices).size() != 1 ||
      computeLoopTile(loop, width).mainIterations == 1)
    return;
  auto *add = loop.getBody()->getTerminator()->getOperand(arg.getArgNumber() - 1).getDefiningOp();
  if (!isa_and_nonnull<arith::AddFOp, arith::AddIOp>(add) || !add->hasAttr(kReductionAxesStr) ||
      !llvm::is_contained(add->getOperands(), arg))
    return;
  // Hoisted tile.full seeds are shared; writable loop carries are separate roots.
  auto [it, inserted] = sumSeeds_.try_emplace({arg.getType(), width}, allocationPlan_.buffers.size());
  if (inserted)
    allocationPlan_.buffers.push_back({totalBitsFromShape({width}, arg.getType(), false), allocationTime(-1), {}});
  allocationPlan_.buffers[it->second].lastUse = allocationTime(entry);
}

void MemoryPeakEstimator::recordVecBuffer(const BufferInfo &info) {
  int64_t bits = info.totalBufferSize;
  if (const int64_t unit = info.scalarAlignment; unit > 0) {
    bits = totalBitsFromShape({unit}, info.elementType, false);
  }
  auto &allocation = allocationPlan_.root({info.Index, false});
  allocation.bits = bits;
  allocation.definition = allocationTime(info.allocTime);
  allocation.lastUse = std::max(allocation.lastUse, allocationTime(std::max(info.allocTime, info.freeTime)));
  auto axes = positiveDimLoopIndicesPrefix(info.dimLoopIndices);
  if (axes.size() != 1 || !info.originalValue || axes.front() <= 0) {
    return;
  }
  if (isa<IntegerType, FloatType>(info.elementType) && !info.isScalar && !info.scalarAlignment &&
      (!info.ptoDimAlignElems.empty() || info.dimLoopIndices.size() == 1)) {
    allocation.bitsPerColumn = totalBitsFromShape({1}, info.elementType, false);
  }
  const int64_t axis = axes.front();
  Operation *op = info.originalValue.getDefiningOp();
  scf::ForOp loop = op ? findEnclosingAxisLoop(op, axis) : scf::ForOp{};
  if (!loop) {
    return;
  }
  const int64_t tail = getLoopTile(loop).tail;
  if (tail == 0) {
    return;
  }
  const int64_t unit = info.ptoDimAlignElems.empty() ? bufferAllocationUnit(info) : info.ptoDimAlignElems.front();
  const auto exit = loopExitTime(loop);
  auto peeled = allocation;
  peeled.id.second = true;
  peeled.bits = totalBitsFromShape({ceilFactor(tail, unit)}, info.elementType, false);
  // Hoisting moves both invariant transfers (main and peeled) and their
  // casts outside the enclosing loop. Their results span the same users.
  if (!hoistedOps_.contains(op)) {
    peeled.definition = {exit, -1, info.allocTime, 0};
    peeled.lastUse = {exit, -1, std::max(info.allocTime, info.freeTime), 0};
  }
  for (auto &alias : peeled.forbiddenAliases) {
    if (alias.first >= static_cast<int64_t>(bufferInfoList_.size())) continue;
    Value value = bufferInfoList_[alias.first].originalValue;
    alias.second = value && value.getDefiningOp() && loop->isProperAncestor(value.getDefiningOp());
  }
  allocationPlan_.root(peeled.id) = std::move(peeled);
}

static Value nonAliasingOperand(Operation *op) {
  if (isCastLikeElementTypeChangingOp(op)) {
    // A lane-width-changing tile.cast requires separate source and destination storage.
    Type src = op->getOperand(0).getType(), dst = op->getResult(0).getType();
    if (isa<IntegerType, FloatType>(src) && isa<IntegerType, FloatType>(dst) &&
        src.getIntOrFloatBitWidth() != dst.getIntOrFloatBitWidth()) {
      return op->getOperand(0);
    }
  } else if (auto div = dyn_cast<arith::DivFOp>(op)) {
    auto lhs = div.getLhs().getDefiningOp<arith::ConstantFloatOp>();
    if (lhs && lhs.value().isExactlyValue(1.0) && !isConstantSsaValue(div.getRhs())) return div.getRhs();
  }
  return {};
}

void MemoryPeakEstimator::recordScalarSelectBuffers(const OpRecord &rec) {
  const auto time = rec.opTimeIndex;
  const auto bits = bufferInfoList_[rec.outputBufferIndex].totalBufferSize;
  const AllocationId workspace{bufferInfoList_.size() + rec.Index, false};
  allocationPlan_.root({rec.outputBufferIndex, false}).forbiddenAliases.push_back(workspace);
  allocationPlan_.buffers.push_back({bits, allocationTime(time, -2), allocationTime(time)});
  const auto &output = bufferInfoList_[rec.outputBufferIndex];
  if (!output.isScalar && output.dimLoopIndices.size() == 1 && output.dimLoopIndices.front() > 0)
    allocationPlan_.buffers.back().bitsPerColumn = totalBitsFromShape({1}, output.elementType, false);
  // LowerCompositeOps requires a distinct 64-byte workspace for tile.sel.
  allocationPlan_.buffers.push_back(
    {2 * kVectorBlockSizeBit, allocationTime(time, -1), allocationTime(time), {}, workspace});
}

void MemoryPeakEstimator::recordAllocationConstraints(const OpRecord &rec,
                                                      llvm::DenseMap<int64_t, bool> &literalNeedsTile) {
  auto *op = rec.sourceOp;
  if (!op) return;
  const bool scalarBinary = isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp>(op) &&
                            !op->hasAttr(kReductionAxesStr) &&
                            llvm::count_if(op->getOperands(), isConstantSsaValue) == 1;
  for (int64_t id : rec.inputBufferIndexes) {
    Value value = bufferInfoList_[id].originalValue;
    if (!value || !isConstantSsaValue(value)) continue;
    if (!isa<arith::CmpFOp>(op)) literalNeedsTile[id] |= !(rec.selectLiteralTile || scalarBinary);
  }
  if (rec.outputBufferIndex < 0 || rec.isVirtualOp) return;
  if (rec.ptoXorTempTiles) {
    auto &dst = allocationPlan_.root({rec.outputBufferIndex, false});
    for (int64_t input : rec.inputBufferIndexes) dst.forbiddenAliases.emplace_back(input, false);
    return;
  }
  Value operand;
  if (auto select = dyn_cast<arith::SelectOp>(op)) {
    if (rec.opTimeIndex < 0) return;
    operand = select.getCondition();
    if (rec.selectLiteralTile) recordScalarSelectBuffers(rec);
  } else {
    operand = nonAliasingOperand(op);
  }
  auto other = bufferInfoIndexMap_.find(operand);
  if (operand && other != bufferInfoIndexMap_.end())
    allocationPlan_.root({rec.outputBufferIndex, false}).forbiddenAliases.emplace_back(other->second, false);
}

void MemoryPeakEstimator::recordOpScratch(const OpRecord &rec) {
  const int64_t time = rec.opTimeIndex;
  if (rec.selectLiteralTile) return;
  if (auto loop = rowReductions_.lookup(rec.Index)) {
    recordRowReductionBuffers(rec, loop);
    return;
  }
  ArrayRef<int64_t> scratch = rec.extraBufferSizes;
  // PyPTO marks tile.sels tmp as written even on Register. A workspace in
  // a retained loop cannot alias another allocation, including its peeled copy.
  if (rec.scalarSelectScratch) {
    // Only expansion of the data branch replaces its inline broadcast, never the mask.
    auto select = cast<arith::SelectOp>(rec.sourceOp);
    Value data = isConstantSsaValue(select.getTrueValue()) ? select.getFalseValue() : select.getTrueValue();
    if (findInputBuffer(data, rec.expandedInputs, bufferInfoList_) >= 0) scratch = scratch.take_back(1);
    const auto &output = bufferInfoList_[rec.outputBufferIndex];
    auto axis = positiveDimLoopIndicesPrefix(output.dimLoopIndices).front();
    auto loop = findEnclosingAxisLoop(rec.sourceOp, axis);
    if (loop && retainsLoop(loop)) {
      const auto tile = getLoopTile(loop);
      VecAllocation tmp{kVectorBlockSizeBit, allocationTime(time), allocationTime(time)};
      tmp.exclusive = true;
      allocationPlan_.buffers.append(tile.tail ? 2 : 1, tmp);
      scratch = scratch.drop_back();
    }
  } else if (rec.opType != kOpTypeMemRefStore && !rec.expandedInputs.empty()) {
    // The physical zero and expanded tile below replace the inline-HIVM
    // broadcast scratch that was attached to this arithmetic consumer.
    scratch = scratch.take_back(rec.ptoXorTempTiles);
  }
  for (int64_t bits : scratch) {
    if (bits > 0) {
      allocationPlan_.buffers.push_back({bits, allocationTime(time, -1), allocationTime(time, 1)});
    }
  }
}

void MemoryPeakEstimator::expandTaskPipelineAllocations() {
  auto root = input_.taskPipelineRoot;
  const auto entry = allocationTime(pipelineEntry_);
  const auto exit = loopExitTime(root);
  auto &buffers = allocationPlan_.buffers;
  const size_t count = buffers.size();
  for (size_t i = 0; i < count; ++i) {
    auto &buffer = buffers[i];
    if (buffer.definition < entry || buffer.definition[0] > exit) continue;
    // Independent DMA reads can issue before the stage's compute. Keep
    // dependencies in retained inner loops scoped to their enclosing loop.
    auto index = buffer.id.first;
    if (index >= 0 && static_cast<size_t>(index) < bufferInfoList_.size()) {
      auto value = bufferInfoList_[index].originalValue;
      auto load = value ? value.getDefiningOp<memref::LoadOp>() : memref::LoadOp{};
      if (load) {
        auto earliest = entry;
        for (auto loop = load->getParentOfType<scf::ForOp>(); loop && loop != root;
             loop = loop->getParentOfType<scf::ForOp>()) {
          if (!retainsLoop(loop)) continue;
          earliest = allocationTime(loopEntries_.lookup(loop));
          break;
        }
        buffer.definition = std::min(buffer.definition, earliest);
      }
    }
    buffer.stage = 1;
    auto clone = buffer;
    clone.stage = 2;
    buffers.push_back(std::move(clone));
  }
}

// With one partial vector axis and no folded loop, changing its width
// preserves the main lifetimes. A peeled copy may disappear (zero tail).
bool MemoryPeakEstimator::hasStablePipelineWidths() const {
  // Different alignment units for one source can make expansions share
  // storage at a smaller width, invalidating the current live-set bound.
  if (mixedBroadcastUnits_ || input_.tileUpperBoundPerLoop.empty()) return false;
  auto axis = input_.tileUpperBoundPerLoop.begin()->first;
  // Sibling loops with identical ranges may inherit the same vector width.
  // Their unassigned outer tiles use the full extent.
  for (auto [loop, width] : input_.tileUpperBoundPerLoop) {
    if (width != input_.tileUpperBoundPerLoop.lookup(axis) ||
        forOpToIndex_.lookup(loop) != forOpToIndex_.lookup(axis) || foldsReductionLoop(loop) ||
        input_.isWholeTiledLoop.lookup(loop))
      return false;
    if (input_.outerTileSizePerLoop.lookup(loop) == width &&
        (!input_.taskPipelineRoot || !input_.unitParallelLoops.empty()))
      return false;
  }
  return true;
}

void MemoryPeakEstimator::collectPipelineBound(PeakAnalysisResult &out) const {
  if (!hasStablePipelineWidths()) return;
  SmallVector<const VecAllocation *> ordered;
  // Count only buffers with explicit column storage, excluding alignment padding.
  for (const auto &a : allocationPlan_.buffers) {
    if (a.stage != 2 && a.bitsPerColumn) ordered.push_back(&a);
  }
  llvm::stable_sort(ordered, [](auto *a, auto *b) { return a->definition < b->definition; });
  // Keep a pairwise incompatible set. Stage two is an identical copy
  // which cannot share any storage with stage one.
  SmallVector<const VecAllocation *> live;
  int64_t main = 0, tail = 0;
  for (auto *a : ordered) {
    llvm::erase_if(live, [&](const VecAllocation *b) {
      if (!canShareAllocation(*a, *b)) return false;
      (b->id.second ? tail : main) -= b->bitsPerColumn * (b->stage ? 2 : 1);
      return true;
    });
    live.push_back(a);
    (a->id.second ? tail : main) += a->bitsPerColumn * (a->stage ? 2 : 1);
    if (main > out.mainBits || (main == out.mainBits && tail > out.tailBits)) {
      out.mainBits = main;
      out.tailBits = tail;
    }
  }
}

int64_t MemoryPeakEstimator::planVecAllocations(PeakAnalysisResult &out) {
  auto &allocations = allocationPlan_.buffers;
  // Compare uses do not materialize a literal. Other uses agree on scalar fusion or require a tile.
  llvm::DenseMap<int64_t, bool> literalNeedsTile;
  for (const auto &rec : perOpList_) recordAllocationConstraints(rec, literalNeedsTile);
  for (const BufferInfo &info : bufferInfoList_) {
    if (!info.isValid || info.allocTime < 0 || info.totalBufferSize <= 0 ||
        (literalNeedsTile.count(info.Index) && !literalNeedsTile.lookup(info.Index))) {
      continue;
    }
    recordVecBuffer(info);
  }
  for (int64_t idx : TimelineOpIndexList) recordOpScratch(perOpList_[idx]);
  for (auto [loop, entry] : loopEntries_) {
    if (!retainsLoop(loop)) {
      continue;
    }
    const auto start = allocationTime(entry);
    const auto end = allocationTime(loopExitTime(loop));
    for (VecAllocation &allocation : allocations) {
      if (allocation.definition < start && start <= allocation.lastUse && allocation.lastUse < end) {
        allocation.lastUse = end;
      }
    }
  }
  llvm::erase_if(allocations, [](const VecAllocation &a) { return !a.bits; });
  if (input_.taskPipelineRoot) expandTaskPipelineAllocations();
  int64_t peak = computeVecAllocationFootprint(allocations, input_.vecUbLimitBytes);
  if (peak > input_.vecUbLimitBytes * akg::kNpuBitsPerByte) collectPipelineBound(out);
  return peak;
}

int64_t MemoryPeakEstimator::computePeakBits() {
  int64_t peakBitsOut = 0;
  for (const auto &entry : inplaceChainSummary_) {
    peakBitsOut = std::max(peakBitsOut, chainPeakAllocatedEndBits(entry.second));
  }
  return peakBitsOut;
}

// Share only the structural prefix within a band. Whole or folded Vec loops
// can affect CSE, and reduction seeds already encode the current width.
bool MemoryPeakEstimator::canReuseTimeline(const PeakAnalysisInput &prior) const {
  const auto &bounds = input_.tileUpperBoundPerLoop;
  return prior.func == input_.func && prior.planVecAllocations == input_.planVecAllocations &&
         prior.taskPipelineRoot == input_.taskPipelineRoot && prior.unitParallelLoops == input_.unitParallelLoops &&
         prior.isWholeTiledLoop == input_.isWholeTiledLoop && bounds.size() == prior.tileUpperBoundPerLoop.size() &&
         llvm::all_of(bounds, [&](auto entry) { return prior.tileUpperBoundPerLoop.count(entry.first); });
}

int64_t MemoryPeakEstimator::prepareTimeline(PeakAnalysisCache *cache) {
  const auto &bounds = input_.tileUpperBoundPerLoop;
  if (cache && input_.planVecAllocations && llvm::any_of(bounds, [&](auto entry) {
        return foldsLoopForHoist(entry.first) || getLoopTile(entry.first).coversWholeLoop();
      }))
    cache = nullptr;
  if (cache && *cache && canReuseTimeline((*cache)->input_)) {
    auto input = std::move(input_);
    *this = **cache;
    input_ = std::move(input);
    for (auto &info : bufferInfoList_) info.totalBufferSize = totalBitsfromBuffer(info);
    for (auto [op, result] : inlineBroadcasts_) {
      auto &rec = perOpList_[op];
      rec.extraBufferSizes.clear();
      modelInlineBroadcast(rec, bufferInfoList_[result]);
    }
    return lastTime_;
  }
  initPerOp_();
  if (input_.enablePto) propagatePtoDimPadding();
  analyzeConditionalControlFlow_();
  lastTime_ = buildBufferTimeline();
  if (cache && sumSeeds_.empty() &&
      llvm::none_of(perOpList_, [](const OpRecord &rec) { return rec.ptoXorTempTiles != 0; })) {
    equivalentOpBufferMap_.clear();
    *cache = std::make_shared<MemoryPeakEstimator>(*this);
  }
  return lastTime_;
}

void MemoryPeakEstimator::run(PeakAnalysisResult &out, PeakAnalysisCache *cache) {
  out = PeakAnalysisResult{};
  if (input_.func.getOperation() == nullptr) {
    return;
  }
  if (cache && *cache && (*cache)->input_.func == input_.func) {
    orderedForOps_ = (*cache)->orderedForOps_;
    forOpToIndex_ = (*cache)->forOpToIndex_;
  }
  buildForOpWalkOrder_();
  normalizeTileBounds();
  const int64_t lastTime = prepareTimeline(cache);
  modelOperationBuffers();
  modelStoreAndBroadcastBuffers();
  for (OpRecord &rec : perOpList_) {
    if (rec.ptoXorTempTiles)
      rec.extraBufferSizes.append(rec.ptoXorTempTiles, bufferInfoList_[rec.outputBufferIndex].totalBufferSize);
  }
  invalidateFullyInlinedBrcCstBuffers_();
  computeBufferLifetimes(lastTime);
  out.hasVecAllocations =
    hasHoistedLiteral_ || input_.taskPipelineRoot || !rowReductions_.empty() || !broadcastExpansions_.empty();
  if (input_.planVecAllocations && !out.hasVecAllocations) {
    out.hasVecAllocations =
      llvm::any_of(perOpList_, [](const OpRecord &rec) { return rec.selectLiteralTile || rec.scalarSelectScratch; });
  }
  if (out.hasVecAllocations) {
    out.PeakBits = planVecAllocations(out);
  } else {
    analyzeIntraOpInplace();
    analyzeInterOpInplace();
    out.PeakBits = computePeakBits();
  }
  out.valid = true;
}

void setTileUpperBoundForLoop(PeakAnalysisInput &input, scf::ForOp forOp, int64_t tileUpperBound) {
  if (!forOp) {
    return;
  }
  if (tileUpperBound <= 0) {
    input.tileUpperBoundPerLoop.erase(forOp);
    return;
  }
  input.tileUpperBoundPerLoop[forOp] = tileUpperBound;
}

void fillTileUpperBoundsByWalkOrder(PeakAnalysisInput &input, llvm::ArrayRef<int64_t> bounds) {
  input.tileUpperBoundPerLoop.clear();
  if (!input.func) {
    return;
  }
  unsigned i = 0;
  input.func.walk([&input, &bounds, &i](scf::ForOp forOp) {
    if (i < bounds.size() && bounds[i] > 0) {
      input.tileUpperBoundPerLoop[forOp] = bounds[i];
    }
    ++i;
  });
}

int64_t estimateAndPrintPeakWithUnitTileSize(func::FuncOp func) {
  PeakAnalysisInput input;
  input.func = func;
  input.enableMultibuffer = true;
  input.alignBufferSizeTo256Bits = false;
  if (func) {
    func.walk([&input](scf::ForOp forOp) {
      input.tileUpperBoundPerLoop[forOp] = 1;
      input.isReduceXorAllVectorizeLoop[forOp] = false;
    });
  }

  std::string funcName;
  if (func) {
    funcName = func.getSymName().str();
  }
  PeakAnalysisResult result;
  MemoryPeakEstimator estimator(std::move(input));
  estimator.run(result);
  estimator.dumpInplaceChains(llvm::dbgs());

  if (!funcName.empty()) {
    llvm::dbgs() << "// peak unit-tile @" << funcName << " valid=" << result.valid << " PeakBits=" << result.PeakBits
                 << '\n';
  } else {
    llvm::dbgs() << "// peak unit-tile valid=" << result.valid << " PeakBits=" << result.PeakBits << '\n';
  }
  return result.PeakBits;
}

void estimatePeakForTiling(const PeakAnalysisInput &analysisInput, PeakAnalysisResult &out, PeakAnalysisCache *cache) {
  func::FuncOp func = analysisInput.func;

  MemoryPeakEstimator estimator(analysisInput);
  estimator.run(out, cache);

  llvm::dbgs() << "// analysis @" << func.getSymName().str() << " valid=" << out.valid << " PeakBits=" << out.PeakBits
               << " tileBounds=[";
  if (func) {
    bool first = true;
    func.walk([&first, &analysisInput](scf::ForOp forOp) {
      if (!first) {
        llvm::dbgs() << ", ";
      }
      first = false;
      auto it = analysisInput.tileUpperBoundPerLoop.find(forOp);
      llvm::dbgs() << (it != analysisInput.tileUpperBoundPerLoop.end() ? it->second : 0);
    });
  }
  llvm::dbgs() << "]\n";
  // if debug, use estimator.dumpInplaceChains(llvm::dbgs()); to dump the inplace chains
}

}  // namespace mlir
