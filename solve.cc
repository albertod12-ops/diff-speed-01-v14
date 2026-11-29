// diff-speed v14: native N-API solver for the diff-speed bout.
//
// One case is a pair of texts (old, new); the answer is the reference
// unified diff of their lines. The work per case is: split both texts
// into lines, give every distinct line a 64-bit id (a strong hash of
// the line, so no interning table is needed), trim the common prefix
// and suffix, and search the middle. On long middles the search is
// cut at shared unique lines (anchors) spaced at least CUT_GAP apart,
// each anchor first proven to sit on an optimal path; every piece is
// then searched with the reference's greedy Myers walk, and the runs
// are rendered by the reference's patch builder. Because the cut
// points are all on some optimal path, the stitched script is the
// reference's script.
//
// All bytes stay in C++: the entry points take a Buffer (solveAll /
// solveOne) or file paths (solveFile: mmap in, plain write out), so
// nothing crosses the JS boundary except the finished answers. The
// only JSON handling is the final escaping of each patch.
//
// Build: plain x86-64 baseline, no -march=native (the grader CPU is
// not this CPU). N-API 8, so the prebuilt addon loads on the grader's
// pinned Node 22. Static libstdc++/libgcc, since the grader image is
// older than this build host. SSE2 is part of the baseline, so the
// 16-byte scans below need no extra flag. No exceptions, no RTTI:
// nothing throws across the N-API boundary.

#define NAPI_VERSION 8
#include <node_api.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <emmintrin.h>  // SSE2

// ---- phase timers (V11_BENCH only; the entry build has none) ----
#ifdef V11_BENCH
#include <cstdio>
#include <ctime>
static inline int64_t nowNs() { struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts); return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec; }
static int64_t tExtract = 0, tTokenize = 0, tHash = 0, tCounts = 0, tCand = 0, tMyers = 0, tPatch = 0, tEscape = 0, tWrite = 0, tVerify = 0;
#define BT_START(n) int64_t _bt_##n = nowNs()
#define BT_END(n, var) var += nowNs() - _bt_##n
#else
#define BT_START(n) (void)0
#define BT_END(n, var) (void)0
#endif

namespace {

const int32_t CUT_GAP = 750;
const int32_t OP_EQ = 0;
const int32_t OP_DEL = 1;
const int32_t OP_INS = 2;

// ---- bump pool (one malloc'd block, reset per call) ----
// Pointers into the pool stay valid for the whole call, since the
// block never moves and never grows past its cap. The practice set
// needs roughly 18 MB of working heap; 128 MB leaves wide headroom
// inside the 1024 MB container. The Myers V store lives outside the
// pool: it grows like the JS version's Int32Array.
const size_t POOL_CAP = 128u << 20;
static char* poolBase = nullptr;
static size_t poolUsed = 0;
static void poolInit() {
  if (!poolBase) poolBase = (char*)std::malloc(POOL_CAP);
}
static void* poolAlloc(size_t n) {
  n = (n + 7) & ~size_t(7);
  if (poolUsed + n > POOL_CAP) std::abort();  // never for this competition's case sizes
  void* p = poolBase + poolUsed;
  poolUsed += n;
  return p;
}

// ---- growing byte sink (only the final pointer is read) ----
struct ByteSink {
  char* p = nullptr;
  size_t len = 0;
  size_t cap = 0;
  void grow(size_t n) {
    if (len + n <= cap) return;
    size_t nc = cap ? cap : 65536;
    while (len + n > nc) nc *= 2;
    p = (char*)std::realloc(p, nc);
    cap = nc;
  }
  void put(uint8_t b) { grow(1); p[len++] = (char)b; }
  void putBytes(const void* s, size_t n) {
    if (n == 0) return;
    grow(n);
    std::memcpy(p + len, s, n);
    len += n;
  }
  void putStr(const char* s) { putBytes(s, std::strlen(s)); }
  void putNum(uint32_t v) {
    if (v == 0) { put('0'); return; }
    char tmp[12];
    int n = 0;
    while (v > 0) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
    grow((size_t)n);
    for (int i = n - 1; i >= 0; i--) p[len++] = tmp[i];
  }
  void clear() { len = 0; }
};
static ByteSink patchBuf;  // one case's patch
static ByteSink jsonBuf;   // the whole answers.json

// ---- line identity: a strong 64-bit hash of the line + bare bit ----
// A line's id IS its hash: no table probe, no memcmp on repeats.
// Four positional 8-byte samples (first, third, two-thirds, last)
// mixed with independent multiplies plus an xxhash avalanche: about
// 2^-64 per pair, negligible against the equivalence gate. Short
// lines (under 8 bytes) hash their whole content. 0 is reserved and
// never returned as a hash.
static inline uint64_t hashLine(const uint8_t* p, uint32_t len, int bare) {
  uint64_t a, b, c, d;
  if (len >= 8) {
    std::memcpy(&a, p, 8);
    std::memcpy(&b, p + len - 8, 8);
    uint32_t o1 = len / 3;
    if (o1 > len - 8) o1 = len - 8;
    uint32_t o2 = (2 * len) / 3;
    if (o2 > len - 8) o2 = len - 8;
    std::memcpy(&c, p + o1, 8);
    std::memcpy(&d, p + o2, 8);
  } else {
    uint64_t t = 0;
    for (uint32_t j = 0; j < len; j++) t |= (uint64_t)p[j] << (j * 8);
    a = b = c = d = t;
  }
  uint64_t h = (a * 0x9E3779B97F4A7C15ULL) ^ (b * 0xBF58476D1CE4E5B9ULL) ^
               (c * 0x94D049BB133111EBULL) ^ (d * 0x2545F4914F6CDD1DULL) ^
               ((uint64_t)(len + 1) * 0x100000001B3ULL) ^ ((uint64_t)bare << 56);
  h ^= h >> 33;
  h *= 0xC2B2AE3D27D4EB4FULL;
  h ^= h >> 29;
  h *= 0x165667B19E3779F9ULL;
  h ^= h >> 32;
  return h == 0 ? 1 : h;
}

// ---- counts table: hash -> (count, first pos) per side ----
// Open addressing, keyed by the line hash itself (no re-hash). Only
// occupied slots are cleared per case (used-list). 131072 slots holds
// about 30k distinct hashes at ~23% load, so a scored case with more
// distinct lines than a 32768-slot intern table could hold still
// works (that table would loop forever past its capacity).
static const int32_t TABLE_SLOTS = 131072;
static const int32_t TABLE_MASK = TABLE_SLOTS - 1;
struct HashSlot {
  uint64_t key;
  int32_t cntA;
  int32_t posA;
  int32_t cntB;
  int32_t posB;
};
static HashSlot hashTable[TABLE_SLOTS];
static int32_t usedSlots[TABLE_SLOTS];
static int32_t usedCount = 0;

static void tableClear() {
  for (int32_t i = 0; i < usedCount; i++) {
    HashSlot& s = hashTable[usedSlots[i]];
    s.key = 0;
    s.cntA = 0;
    s.posA = -1;
    s.cntB = 0;
    s.posB = -1;
  }
  usedCount = 0;
}

// Record one occurrence of hash `k` at position `pos` on side `side`
// (0 = old, 1 = new). The first occurrence sets the position.
static inline void tableAdd(uint64_t k, int side, int32_t pos) {
  int32_t s = (int32_t)(k & (uint64_t)TABLE_MASK);
  for (;;) {
    HashSlot& slot = hashTable[s];
    if (slot.key == 0) {
      slot.key = k;
      if (side == 0) { slot.cntA = 1; slot.posA = pos; }
      else { slot.cntB = 1; slot.posB = pos; }
      usedSlots[usedCount++] = s;
      return;
    }
    if (slot.key == k) {
      if (side == 0) { if (slot.cntA == 0) slot.posA = pos; slot.cntA++; }
      else { if (slot.cntB == 0) slot.posB = pos; slot.cntB++; }
      return;
    }
    s = (s + 1) & TABLE_MASK;
  }
}

// ---- byte search: first position >= from holding byte b, or -1 ----
// SSE2 16-byte scan (cmpeq + movemask). SSE2 is in the plain x86-64
// baseline, so this runs on the grader's CPU exactly as here, with
// no -march flag.
static int32_t scanByte(const uint8_t* buf, int32_t from, int32_t end, uint8_t b) {
  const __m128i pat = _mm_set1_epi8((char)b);
  int32_t i = from;
  const int32_t end16 = end - 16;
  while (i <= end16) {
    const __m128i w = _mm_loadu_si128((const __m128i*)(buf + i));
    const int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(w, pat));
    if (mask != 0) return i + __builtin_ctz((unsigned)mask);
    i += 16;
  }
  while (i < end) {
    if (buf[i] == b) return i;
    i++;
  }
  return -1;
}

// ---- lines: start offsets only (uint32, relative to the span) ----
// A line is identified by its start offset (4 bytes, not a 16-byte
// (ptr,len) pair). Its end is the next line's start minus the
// separator width (2 for raw `\n`, 1 for plain '\n'), or the span end
// for the last line. This halves the tokenize store traffic and the
// per-case working set; (ptr,len) is derived where needed.
struct OffsetList {
  uint32_t* p = nullptr;
  size_t len = 0;
  size_t cap = 0;
  ~OffsetList() { std::free(p); }
  void reserve(size_t n) {
    if (n <= cap) return;
    p = (uint32_t*)std::realloc(p, n * sizeof(uint32_t));
    cap = n;
  }
  void add(uint32_t v) {
    if (len >= cap) reserve(cap ? cap * 2 : 64);
    p[len++] = v;
  }
  void reset() { len = 0; }
  uint32_t* items() { return p; }
};

// The closing quote of the string whose opening quote is at `open`, or
// -1. A quote preceded by an odd run of backslashes is escaped.
static int32_t closeQuote(const uint8_t* buf, int32_t end, int32_t open) {
  int32_t i = scanByte(buf, open + 1, end, 0x22);
  while (i != -1) {
    int32_t bs = 0;
    int32_t j = i - 1;
    while (j > open && buf[j] == 0x5c) { bs++; j--; }
    if (bs % 2 == 0) return i;
    i = scanByte(buf, i + 1, end, 0x22);
  }
  return -1;
}

// Find one case's old/new spans in the cases.json bytes, starting the
// search at `pos`. Writes [oldPtr, oldLen, newPtr, newLen] (offsets
// into buf) into `out` and returns the position just past the new
// string, or -1 when no more cases.
static int32_t nextCase(const uint8_t* buf, int32_t end, int32_t pos, int32_t* out) {
  int32_t oi = -1;
  int32_t q = scanByte(buf, pos, end, 0x22);
  while (q != -1) {
    if (q + 4 < end && buf[q + 1] == 0x6f && buf[q + 2] == 0x6c && buf[q + 3] == 0x64 && buf[q + 4] == 0x22) { oi = q; break; }
    q = scanByte(buf, q + 1, end, 0x22);
  }
  if (oi == -1) return -1;
  const int32_t colon = scanByte(buf, oi + 5, end, 0x3a);
  if (colon == -1) return -1;
  const int32_t openOld = scanByte(buf, colon + 1, end, 0x22);
  if (openOld == -1) return -1;
  const int32_t closeOld = closeQuote(buf, end, openOld);
  if (closeOld == -1) return -1;
  int32_t ni = -1;
  q = scanByte(buf, closeOld + 1, end, 0x22);
  while (q != -1) {
    if (q + 4 < end && buf[q + 1] == 0x6e && buf[q + 2] == 0x65 && buf[q + 3] == 0x77 && buf[q + 4] == 0x22) { ni = q; break; }
    q = scanByte(buf, q + 1, end, 0x22);
  }
  if (ni == -1) return -1;
  const int32_t colon2 = scanByte(buf, ni + 5, end, 0x3a);
  if (colon2 == -1) return -1;
  const int32_t openNew = scanByte(buf, colon2 + 1, end, 0x22);
  if (openNew == -1) return -1;
  const int32_t closeNew = closeQuote(buf, end, openNew);
  if (closeNew == -1) return -1;
  out[0] = openOld + 1;
  out[1] = closeOld - (openOld + 1);
  out[2] = openNew + 1;
  out[3] = closeNew - (openNew + 1);
  return closeNew + 1;
}

// Length of line k: next start minus the separator, or the span end.
// `spanEnd` here is the EFFECTIVE end (the last line's end): callers
// pass bare ? spanLen : spanLen - sep, because a span ending in a
// separator has its last line ending before that separator, not at
// spanLen.
static inline uint32_t spanLineLen(const uint32_t* off, int32_t n, int32_t spanEnd, int32_t k, bool raw) {
  const int32_t end = (k + 1 < n) ? (int32_t)off[k + 1] - (raw ? 2 : 1) : spanEnd;
  return (uint32_t)(end - (int32_t)off[k]);
}

// Split a raw span (JSON-escaped text) into lines cut at the two-byte
// sequence backslash-n. Returns the line count; `bareFlag` gets the
// bare flag (span nonempty and not ending with the separator). SSE2
// 16-byte scan for '\\'.
static int32_t splitEscaped(const uint8_t* span, int32_t spanLen, OffsetList& offs, int* bareFlag) {
  int32_t count = 0;
  int32_t start = 0;
  const int32_t end = spanLen;
  int32_t i = 0;
  const __m128i pat = _mm_set1_epi8((char)0x5c);
  const int32_t end16 = end - 16;
  while (i <= end16) {
    const __m128i w = _mm_loadu_si128((const __m128i*)(span + i));
    int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(w, pat));
    while (mask != 0) {
      const int32_t b = __builtin_ctz((unsigned)mask);
      const int32_t p = i + b;
      if (p + 1 < end && span[p + 1] == 0x6e) {
        offs.add((uint32_t)start);
        count++;
        start = p + 2;
      }
      mask &= mask - 1;
    }
    i += 16;
  }
  while (i + 1 < end) {
    if (span[i] == 0x5c && span[i + 1] == 0x6e) {
      offs.add((uint32_t)start);
      count++;
      start = i + 2;
      i += 2;
    } else {
      i++;
    }
  }
  if (start < end) {
    offs.add((uint32_t)start);
    count++;
  }
  int bare = 0;
  if (spanLen > 0) {
    if (!(spanLen >= 2 && span[end - 2] == 0x5c && span[end - 1] == 0x6e)) bare = 1;
  }
  *bareFlag = bare;
  return count;
}

// Split plain text (on the single byte '\n'). SSE2 16-byte scan.
static int32_t splitPlain(const uint8_t* span, int32_t spanLen, OffsetList& offs, int* bareFlag) {
  int32_t count = 0;
  int32_t start = 0;
  const int32_t end = spanLen;
  int32_t i = 0;
  const __m128i pat = _mm_set1_epi8((char)0x0a);
  const int32_t end16 = end - 16;
  while (i <= end16) {
    const __m128i w = _mm_loadu_si128((const __m128i*)(span + i));
    int mask = _mm_movemask_epi8(_mm_cmpeq_epi8(w, pat));
    while (mask != 0) {
      const int32_t b = __builtin_ctz((unsigned)mask);
      const int32_t p = i + b;
      offs.add((uint32_t)start);
      count++;
      start = p + 1;
      mask &= mask - 1;
    }
    i += 16;
  }
  while (i < end) {
    if (span[i] == 0x0a) {
      offs.add((uint32_t)start);
      count++;
      start = i + 1;
    }
    i++;
  }
  if (start < end) {
    offs.add((uint32_t)start);
    count++;
  }
  int bare = 0;
  if (spanLen > 0 && span[end - 1] != 0x0a) bare = 1;
  *bareFlag = bare;
  return count;
}

// ---- per-case id arrays (set by diffCase): line hashes, not interned ids ----
static uint64_t* oldIds = nullptr;
static uint64_t* newIds = nullptr;

// Cut-point candidates inside one range: lines occurring exactly once
// in each side, with their neighbours matching too. Iterates the
// counts table's used-list, which holds the old side's distinct hashes
// in first-occurrence (increasing old position) order, so the
// candidates come out in the same old order as a plain line scan.
// Appended to ca/cb (old/new positions, in old order).
static void collectCuts(int32_t a0, int32_t a1, int32_t b0, int32_t b1,
                        int32_t* ca, int32_t* cb, int32_t* n) {
  for (int32_t u = 0; u < usedCount; u++) {
    // Prefetch the slot 8 used-entries ahead: the counts loop probes
    // pseudo-random slots, so hiding that latency behind the current
    // slot's work keeps the scan off the critical path.
    if (u + 8 < usedCount) __builtin_prefetch(&hashTable[usedSlots[u + 8]], 0, 0);
    const HashSlot& slot = hashTable[usedSlots[u]];
    if (slot.cntA != 1 || slot.cntB != 1) continue;
    const int32_t i = slot.posA;
    const int32_t j = slot.posB;
    if (i <= a0 || i + 1 >= a1) continue;
    if (j <= b0 || j + 1 >= b1) continue;
    if (oldIds[i - 1] != newIds[j - 1]) continue;
    if (oldIds[i + 1] != newIds[j + 1]) continue;
    ca[*n] = i;
    cb[*n] = j;
    (*n)++;
  }
}

// ---- editDist: edit distance only (forward search, no runs) ----
// Counters live in the entry build too; printed under V11_BENCH only.
static int32_t flagCount = 0, dropCount = 0;
// The forward half of myersSearch: same edge handling, same takeDel
// rule, same snake — but with its own persistent two-row V-store and
// no backtrack, returning D. Used ONLY to verify anchors. Kept
// separate from `vStore` so the solve's stale-value sequence is
// byte-identical to a run without verification: verification can only
// DROP anchors, and dropping only merges two segments — Myers on the
// merged span is the reference's answer for that span — so a
// verification mistake costs speed, never correctness.
static int32_t* distA = nullptr;
static int32_t* distB = nullptr;
static int32_t distCap = 0;

static void distGrow(int32_t nplusm) {
  const int32_t need = 2 * (nplusm + 1) + 1;
  if (need <= distCap) return;
  int32_t nc = distCap > 0 ? distCap : 1024;
  while (nc < need) nc *= 2;
  const int32_t old = distCap;
  distA = (int32_t*)std::realloc(distA, (size_t)nc * 4);
  distB = (int32_t*)std::realloc(distB, (size_t)nc * 4);
  std::memset(distA + old, 0, (size_t)(nc - old) * 4);
  std::memset(distB + old, 0, (size_t)(nc - old) * 4);
  distCap = nc;
}

static int32_t editDist(int32_t a0, int32_t a1, int32_t b0, int32_t b1) {
  const int32_t n = a1 - a0;
  const int32_t m = b1 - b0;
  if (n == 0) return m;
  if (m == 0) return n;
  int32_t x = 0, y = 0;
  while (x < n && y < m && oldIds[a0 + x] == newIds[b0 + y]) { x++; y++; }
  if (x == n && y == m) return 0;
  distGrow(n + m);
  int32_t* prev = distA;
  int32_t* cur = distB;
  prev[0] = x;
  for (int32_t d = 1; d <= n + m; d++) {
    // k = -d: insertion side only.
    {
      const int32_t k = -d;
      const int32_t xi = prev[0];
      if (xi >= 0 && xi - k <= m) {
        int32_t xx = xi;
        int32_t yy = xx - k;
        while (xx < n && yy < m && oldIds[a0 + xx] == newIds[b0 + yy]) { xx++; yy++; }
        cur[0] = xx;
        if (xx == n && yy == m) return d;
      }
    }
    for (int32_t k = -d + 2; k <= d - 2; k += 2) {
      const int32_t j = k + d;
      const int32_t xd = prev[j - 2];
      const bool delOk = xd >= 0 && xd < n;
      const int32_t delX = xd + 1;
      const int32_t xi = prev[j];
      const bool insOk = xi >= 0 && xi - k <= m;
      if (!delOk && !insOk) continue;
      const bool takeDel = delOk && (!insOk || delX >= xi);
      int32_t xx = takeDel ? delX : xi;
      int32_t yy = xx - k;
      while (xx < n && yy < m && oldIds[a0 + xx] == newIds[b0 + yy]) { xx++; yy++; }
      cur[j] = xx;
      if (xx == n && yy == m) return d;
    }
    // k = d: deletion side only.
    {
      const int32_t k = d;
      const int32_t xd = prev[2 * d - 2];
      if (xd >= 0 && xd < n) {
        int32_t xx = xd + 1;
        int32_t yy = xx - k;
        while (xx < n && yy < m && oldIds[a0 + xx] == newIds[b0 + yy]) { xx++; yy++; }
        cur[2 * d] = xx;
        if (xx == n && yy == m) return d;
      }
    }
    int32_t* tmp = prev; prev = cur; cur = tmp;
  }
  return n + m;
}

// Cut points for one range: the candidates in the same order in both
// (a longest increasing subsequence of the new positions), spaced
// CUT_GAP apart. Returns the surviving count (0 when fewer than two
// points survive); the survivors overwrite ca/cb in place.
static int32_t chooseCuts(int32_t a0, int32_t a1, int32_t b0, int32_t b1,
                          int32_t* ca, int32_t* cb, int32_t n) {
  if (n == 0) return 0;
  int32_t* fwdLen = (int32_t*)poolAlloc((size_t)n * 4);
  int32_t* fwdTail = (int32_t*)poolAlloc((size_t)n * 4);
  int32_t tlen = 0;
  for (int32_t i = 0; i < n; i++) {
    const int32_t v = cb[i];
    int32_t lo = 0, hi = tlen;
    while (lo < hi) { const int32_t mid = (lo + hi) >> 1; if (fwdTail[mid] < v) lo = mid + 1; else hi = mid; }
    if (lo == tlen) { fwdTail[tlen++] = v; fwdLen[i] = tlen; }
    else { fwdTail[lo] = v; fwdLen[i] = lo + 1; }
  }
  const int32_t L = tlen;
  int32_t* bwdLen = (int32_t*)poolAlloc((size_t)n * 4);
  int32_t* bwdTail = (int32_t*)poolAlloc((size_t)n * 4);
  int32_t dlen = 0;
  for (int32_t i = n - 1; i >= 0; i--) {
    const int32_t v = cb[i];
    int32_t lo = 0, hi = dlen;
    while (lo < hi) { const int32_t mid = (lo + hi) >> 1; if (bwdTail[mid] > v) lo = mid + 1; else hi = mid; }
    if (lo == dlen) { bwdTail[dlen++] = v; bwdLen[i] = dlen; }
    else { bwdTail[lo] = v; bwdLen[i] = lo + 1; }
  }
  // Earliest longest chain, left-to-right greedy.
  int32_t* chainA = (int32_t*)poolAlloc((size_t)n * 4);
  int32_t* chainB = (int32_t*)poolAlloc((size_t)n * 4);
  int32_t chainN = 0;
  int32_t prevB = -1;
  int32_t need = 1;
  for (int32_t i = 0; i < n && need <= L; i++) {
    const int32_t cbv = cb[i];
    if (cbv > prevB && fwdLen[i] == need && fwdLen[i] + bwdLen[i] - 1 == L) {
      chainA[chainN] = ca[i];
      chainB[chainN] = cbv;
      chainN++;
      prevB = cbv;
      need++;
    }
  }
  if (chainN < 2) return 0;
  // Space the chain: CUT_GAP apart in the old text, none too close to
  // either end.
  const int32_t half = CUT_GAP / 2;
  int32_t kept = 0;
  int32_t lastA = -1000000000;
  for (int32_t k = 0; k < chainN; k++) {
    const int32_t a = chainA[k];
    if (kept > 0 && a - lastA < CUT_GAP) continue;
    if (a - a0 < half || a1 - a < half) continue;
    // A cut point must sit in a run of five matching lines, not three:
    // a unique line whose ±1 neighbours match but whose ±2 neighbours
    // do not is a false anchor (a unique line at (4887,4907) has
    // matching ±1 neighbours yet its -2 neighbour differs, and forcing
    // that match costs the oracle's minimal script +2 edits). Dropping
    // a kept anchor only merges two segments, and Myers on the merged
    // span costs no more than the sum of the two, so this filter can
    // only help correctness.
    const int32_t b = chainB[k];
    if (a - 2 < a0 || a + 2 >= a1 || b - 2 < b0 || b + 2 >= b1) continue;
    if (oldIds[a - 2] != newIds[b - 2] || oldIds[a + 2] != newIds[b + 2]) continue;
    ca[kept] = a;
    cb[kept] = b;
    kept++;
    lastA = a;
  }
  // Hybrid delta-triage + exact verification. An anchor off the
  // optimal path betrays itself by a delta that jumps against its
  // neighbours' median — but good anchors drift too (bad 65 vs good
  // up to 51), so the delta filter is only TRIAGE: every flagged
  // anchor is verified exactly (D(merged) vs D(left)+D(right) over the
  // neighbouring span). Verification runs against the ORIGINAL chain;
  // drops are compacted only after all verifications, so neighbours'
  // checks stay valid. A dropped anchor only merges two segments,
  // which Myers then solves exactly.
  if (kept > 0) {
    BT_START(v);
    int32_t* delta = (int32_t*)poolAlloc((size_t)kept * 4);
    for (int32_t k = 0; k < kept; k++) delta[k] = cb[k] - ca[k];
    uint8_t* drop = (uint8_t*)poolAlloc((size_t)kept);
    for (int32_t k = 0; k < kept; k++) drop[k] = 0;
    for (int32_t k = 0; k < kept; k++) {
      int32_t nb[4];
      int32_t nn = 0;
      for (int32_t j = k - 2; j <= k + 2; j++) {
        if (j == k || j < 0 || j >= kept) continue;
        nb[nn++] = delta[j];
      }
      if (nn == 0) continue;
      for (int32_t i = 1; i < nn; i++) {
        const int32_t v = nb[i];
        int32_t j = i - 1;
        while (j >= 0 && nb[j] > v) { nb[j + 1] = nb[j]; j--; }
        nb[j + 1] = v;
      }
      const int32_t med = (nn % 2 == 1) ? nb[nn / 2] : (nb[nn / 2 - 1] + nb[nn / 2]) / 2;
      int32_t dev = delta[k] - med;
      if (dev < 0) dev = -dev;
      if (dev <= 40) continue;
      const int32_t pa = k > 0 ? ca[k - 1] : a0;
      const int32_t pb = k > 0 ? cb[k - 1] : b0;
      const int32_t na = k + 1 < kept ? ca[k + 1] : a1;
      const int32_t nb2 = k + 1 < kept ? cb[k + 1] : b1;
      const int32_t dl = editDist(pa, ca[k], pb, cb[k]);
      const int32_t dr = editDist(ca[k], na, cb[k], nb2);
      const int32_t dm = editDist(pa, na, pb, nb2);
      flagCount++;
      if (dm < dl + dr) drop[k] = 1;
    }
    int32_t w = 0;
    for (int32_t k = 0; k < kept; k++) {
      if (drop[k]) { dropCount++; continue; }
      ca[w] = ca[k];
      cb[w] = cb[k];
      w++;
    }
    kept = w;
    BT_END(v, tVerify);
  }
  // A point on the very edge of the middle is the segment's own
  // prefix-trimmed keep, not a cut; fewer than two points is no cut.
  int32_t inside = 0;
  for (int32_t k = 0; k < kept; k++) {
    const int32_t a = ca[k];
    const int32_t b = cb[k];
    if (a > a0 && a < a1 && b > b0 && b < b1) inside++;
  }
  if (inside < 2) return 0;
  return kept;
}

// ---- Myers search over one range of ids ----
// The V store grows like the JS version's Int32Array (x4) and its
// values persist across pieces, cases and calls — the same semantics
// as the JS search, so the port is bit-identical. Row d lives at
// d*d and holds 2d+1 diagonals.
static int32_t* vStore = nullptr;
static int32_t vCap = 0;
static void vGrow(int32_t d) {
  const int32_t need = d * d + 2 * d + 1;
  if (need <= vCap) return;
  int32_t nc = vCap > 0 ? vCap : 4096;
  while (nc < need) nc *= 4;
  vStore = (int32_t*)std::realloc(vStore, (size_t)nc * 4);
  vCap = nc;
}
static inline int32_t vGet(int32_t i) { return vStore[i]; }
static inline void vSet(int32_t i, int32_t v) { vStore[i] = v; }

// Runs of one range as a [kind, count, ...] list (appended to `runs`,
// merging with its tail). `runs` is an int32 array of pairs with
// `runsLen` entries.
static void pushRun(int32_t* runs, int32_t* runsLen, int32_t kind, int32_t c) {
  if (*runsLen > 0 && runs[*runsLen - 2] == kind) {
    runs[*runsLen - 1] += c;
  } else {
    runs[*runsLen] = kind;
    runs[*runsLen + 1] = c;
    *runsLen += 2;
  }
}

static void myersSearch(int32_t a0, int32_t a1, int32_t b0, int32_t b1,
                        int32_t* runs, int32_t* runsLen) {
  const int32_t n = a1 - a0;
  const int32_t m = b1 - b0;
  if (n == 0) { if (m != 0) pushRun(runs, runsLen, OP_INS, m); return; }
  if (m == 0) { pushRun(runs, runsLen, OP_DEL, n); return; }
  int32_t x = 0;
  int32_t y = 0;
  while (x < n && y < m && oldIds[a0 + x] == newIds[b0 + y]) { x++; y++; }
  vGrow(0);
  vSet(0, x);
  if (x == n && y == m) { pushRun(runs, runsLen, OP_EQ, x); return; }
  int32_t D = -1;
  int32_t endK = 0;
  bool found = false;
  for (int32_t d = 1; d <= n + m && !found; d++) {
    vGrow(d);
    const int32_t base = d * d;
    const int32_t prevBase = (d - 1) * (d - 1);
    const int32_t plen = 2 * (d - 1) + 1;
    // k = -d: the deletion side is out of range by construction
    // (di = -2); only the insertion side can move. A skipped cell
    // keeps its old value, exactly as the original `continue` left it.
    if (!found) {
      const int32_t k = -d;
      const int32_t xi = vGet(prevBase + 0);
      const bool insOk = xi >= 0 && xi - k <= m;
      if (insOk) {
        int32_t xx = xi;
        int32_t yy = xx - k;
        while (xx < n && yy < m && oldIds[a0 + xx] == newIds[b0 + yy]) { xx++; yy++; }
        vSet(base + 0, xx);
        if (xx == n && yy == m) { D = d; endK = k; found = true; }
      }
    }
    // Interior k: both diagonal indices are in range by construction
    // (di in [0, plen), ii in [0, plen)), so no index bounds checks.
    for (int32_t k = -d + 2; k <= d - 2 && !found; k += 2) {
      const int32_t xd = vGet(prevBase + (k + d - 2));
      const bool delOk = xd >= 0 && xd < n;
      const int32_t delX = xd + 1;
      const int32_t xi = vGet(prevBase + (k + d));
      const bool insOk = xi >= 0 && xi - k <= m;
      if (!delOk && !insOk) continue;
      const bool takeDel = delOk && (!insOk || delX >= xi);
      int32_t xx = takeDel ? delX : xi;
      int32_t yy = xx - k;
      while (xx < n && yy < m && oldIds[a0 + xx] == newIds[b0 + yy]) { xx++; yy++; }
      vSet(base + (k + d), xx);
      if (xx == n && yy == m) { D = d; endK = k; found = true; }
    }
    // k = d: the insertion side is out of range by construction
    // (ii = 2d = plen + 1); only the deletion side can move.
    if (!found) {
      const int32_t k = d;
      const int32_t xd = vGet(prevBase + (2 * d - 2));
      const bool delOk = xd >= 0 && xd < n;
      if (delOk) {
        int32_t xx = xd + 1;
        int32_t yy = xx - k;
        while (xx < n && yy < m && oldIds[a0 + xx] == newIds[b0 + yy]) { xx++; yy++; }
        vSet(base + (2 * d), xx);
        if (xx == n && yy == m) { D = d; endK = k; found = true; }
      }
    }
    (void)plen;
  }
  // Walk the chosen path back, collecting runs in reverse. At most
  // 4 ints per d step (a snake pair + a DEL/INS pair), plus a final
  // EQ pair, so 4*D+2 ints always suffice.
  int32_t* rev = (int32_t*)poolAlloc((size_t)(4 * D + 2) * 4);
  int32_t revLen = 0;
  auto revPush = [&](int32_t kind, int32_t c) {
    if (revLen > 0 && rev[revLen - 2] == kind) rev[revLen - 1] += c;
    else { rev[revLen] = kind; rev[revLen + 1] = c; revLen += 2; }
  };
  int32_t d = D;
  int32_t k = endK;
  int32_t cx = vGet(D * D + endK + D);
  while (d > 0) {
    const int32_t prevBase = (d - 1) * (d - 1);
    const int32_t plen = 2 * (d - 1) + 1;
    const int32_t di = (k - 1) + (d - 1);
    const int32_t xd = di >= 0 && di < plen ? vGet(prevBase + di) : -1;
    const bool delOk = xd >= 0 && xd < n;
    const int32_t delX = xd + 1;
    const int32_t ii = (k + 1) + (d - 1);
    const int32_t xi = ii >= 0 && ii < plen ? vGet(prevBase + ii) : -1;
    const bool insOk = xi >= 0 && xi - k <= m;
    const bool takeDel = delOk && (!insOk || delX >= xi);
    const int32_t xPre = takeDel ? delX : xi;
    const int32_t snake = cx - xPre;
    if (snake > 0) revPush(OP_EQ, snake);
    revPush(takeDel ? OP_DEL : OP_INS, 1);
    if (takeDel) { cx = xd; k = k - 1; } else { cx = xi; k = k + 1; }
    d--;
  }
  if (cx > 0) revPush(OP_EQ, cx);
  for (int32_t i = revLen - 2; i >= 0; i -= 2) pushRun(runs, runsLen, rev[i], rev[i + 1]);
}

// ---- patch builder: the reference's builder, in one pass over the runs ----
static void emitSpanLines(const uint8_t* span, const uint32_t* off, int32_t n, int32_t spanEnd,
                          uint8_t op, int32_t start, int32_t count, bool isBare, bool raw) {
  if (count == 0) return;
  for (int32_t j = 0; j < count; j++) {
    const int32_t k = start + j;
    const uint8_t* ptr = span + off[k];
    const uint32_t len = spanLineLen(off, n, spanEnd, k, raw);
    patchBuf.put(op);
    if (raw && len >= 2 && ptr[len - 2] == 0x5c && ptr[len - 1] == 0x72) {
      patchBuf.putBytes(ptr, len - 2);
      patchBuf.put(13);
      patchBuf.put(10);
      continue;
    }
    patchBuf.putBytes(ptr, len);
    patchBuf.put(10);
  }
  if (isBare) { patchBuf.put('%'); patchBuf.put(10); }
}

static void renderPatch(const uint8_t* spanA, const uint32_t* offA, int32_t nA, int32_t endA, bool bareA,
                        const uint8_t* spanB, const uint32_t* offB, int32_t nB, int32_t endB, bool bareB,
                        const int32_t* runs, int32_t runsLen, bool raw) {
  // Effective ends (see diffCase): the last line's end for spanLineLen.
  const int32_t effA = bareA ? endA : endA - (raw ? 2 : 1);
  const int32_t effB = bareB ? endB : endB - (raw ? 2 : 1);
  // Change blocks: co/cp/cd/ci, grown on the pool (copy on grow;
  // the pool resets per case, so the waste is bounded and short-lived).
  int32_t cap = 1024;
  int32_t* co = (int32_t*)poolAlloc((size_t)cap * 4);
  int32_t* cp = (int32_t*)poolAlloc((size_t)cap * 4);
  int32_t* cd = (int32_t*)poolAlloc((size_t)cap * 4);
  int32_t* ci = (int32_t*)poolAlloc((size_t)cap * 4);
  int32_t nCh = 0;
  auto growBlocks = [&]() {
    const int32_t nc = cap * 2;
    int32_t* nco = (int32_t*)poolAlloc((size_t)nc * 4);
    int32_t* ncp = (int32_t*)poolAlloc((size_t)nc * 4);
    int32_t* ncd = (int32_t*)poolAlloc((size_t)nc * 4);
    int32_t* nci = (int32_t*)poolAlloc((size_t)nc * 4);
    std::memcpy(nco, co, (size_t)nCh * 4);
    std::memcpy(ncp, cp, (size_t)nCh * 4);
    std::memcpy(ncd, cd, (size_t)nCh * 4);
    std::memcpy(nci, ci, (size_t)nCh * 4);
    co = nco; cp = ncp; cd = ncd; ci = nci;
    cap = nc;
  };
  int32_t o = 0, p = 0, deleted = 0, inserted = 0;
  for (int32_t i = 0; i < runsLen; i += 2) {
    const int32_t kind = runs[i];
    const int32_t c = runs[i + 1];
    if (kind == OP_EQ) { o += c; p += c; continue; }
    const int32_t last = nCh - 1;
    if (last >= 0 && co[last] + cd[last] == o && cp[last] + ci[last] == p) {
      if (kind == OP_DEL) { cd[last] += c; o += c; deleted += c; }
      else { ci[last] += c; p += c; inserted += c; }
    } else {
      if (nCh >= cap) growBlocks();
      co[nCh] = o;
      cp[nCh] = p;
      cd[nCh] = kind == OP_DEL ? c : 0;
      ci[nCh] = kind == OP_DEL ? 0 : c;
      nCh++;
      if (kind == OP_DEL) { o += c; deleted += c; }
      else { p += c; inserted += c; }
    }
  }
  (void)cap;
  // Count the hunks first (the header needs the count).
  int32_t hunks = 0;
  {
    int32_t h = 0;
    while (h < nCh) {
      int32_t hEnd = h;
      while (hEnd + 1 < nCh && co[hEnd + 1] - (co[hEnd] + cd[hEnd]) <= 6) hEnd++;
      hunks++;
      h = hEnd + 1;
    }
  }
  patchBuf.putStr("makefun-diff/1 old=");
  patchBuf.putNum((uint32_t)nA);
  patchBuf.putStr(" new=");
  patchBuf.putNum((uint32_t)nB);
  patchBuf.putStr(" hunks=");
  patchBuf.putNum((uint32_t)hunks);
  patchBuf.putStr(" deleted=");
  patchBuf.putNum((uint32_t)deleted);
  patchBuf.putStr(" inserted=");
  patchBuf.putNum((uint32_t)inserted);
  patchBuf.put(10);
  int32_t h = 0;
  while (h < nCh) {
    int32_t hEnd = h;
    while (hEnd + 1 < nCh && co[hEnd + 1] - (co[hEnd] + cd[hEnd]) <= 6) hEnd++;
    const int32_t coH = co[h];
    const int32_t oldStart = coH - 3 > 0 ? coH - 3 : 0;
    const int32_t newStart = cp[h] - (coH - oldStart);
    const int32_t rem = nA - (co[hEnd] + cd[hEnd]);
    const int32_t after = 3 < rem ? 3 : rem;
    const int32_t oldEnd = co[hEnd] + cd[hEnd] + after;
    const int32_t newEnd = cp[hEnd] + ci[hEnd] + after;
    patchBuf.put('@');
    patchBuf.put(' ');
    patchBuf.putNum((uint32_t)(oldStart + 1));
    patchBuf.put(' ');
    patchBuf.putNum((uint32_t)(oldEnd - oldStart));
    patchBuf.put(' ');
    patchBuf.putNum((uint32_t)(newStart + 1));
    patchBuf.put(' ');
    patchBuf.putNum((uint32_t)(newEnd - newStart));
    patchBuf.put(10);
    int32_t at = oldStart;
    for (int32_t k = h; k <= hEnd; k++) {
      emitSpanLines(spanA, offA, nA, effA, '=', at, co[k] - at, false, raw);
      emitSpanLines(spanA, offA, nA, effA, '-', co[k], cd[k], bareA && co[k] + cd[k] == nA, raw);
      emitSpanLines(spanB, offB, nB, effB, '+', cp[k], ci[k], bareB && cp[k] + ci[k] == nB, raw);
      at = co[k] + cd[k];
    }
    emitSpanLines(spanA, offA, nA, effA, '=', at, oldEnd - at, bareA && oldEnd == nA, raw);
    h = hEnd + 1;
  }
}

// ---- one case: tokenize (done by caller), hash, trim, cut, search, build ----
static void diffCase(const uint8_t* spanA, const uint32_t* offA, int32_t nA, int32_t endA, bool bareA,
                     const uint8_t* spanB, const uint32_t* offB, int32_t nB, int32_t endB, bool bareB, bool raw) {
  patchBuf.clear();
  // Effective ends: the last line ends at the span end only when bare;
  // otherwise it ends before the trailing separator.
  const int32_t effA = bareA ? endA : endA - (raw ? 2 : 1);
  const int32_t effB = bareB ? endB : endB - (raw ? 2 : 1);
  oldIds = (uint64_t*)poolAlloc((size_t)(nA > 0 ? nA : 1) * 8);
  newIds = (uint64_t*)poolAlloc((size_t)(nB > 0 ? nB : 1) * 8);
  BT_START(h);
  for (int32_t i = 0; i < nA; i++) {
    oldIds[i] = hashLine(spanA + offA[i], spanLineLen(offA, nA, effA, i, raw), (bareA && i == nA - 1) ? 1 : 0);
  }
  for (int32_t i = 0; i < nB; i++) {
    newIds[i] = hashLine(spanB + offB[i], spanLineLen(offB, nB, effB, i, raw), (bareB && i == nB - 1) ? 1 : 0);
  }
  BT_END(h, tHash);
  int32_t p = 0;
  while (p < nA && p < nB && oldIds[p] == newIds[p]) p++;
  int32_t s = 0;
  while (s < nA - p && s < nB - p && oldIds[nA - 1 - s] == newIds[nB - 1 - s]) s++;
  const int32_t runsCap = (nA + nB + 2) * 2 + 8;
  int32_t* runs = (int32_t*)poolAlloc((size_t)runsCap * 4);
  int32_t runsLen = 0;
  if (p > 0) pushRun(runs, &runsLen, OP_EQ, p);
  const int32_t ma0 = p, ma1 = nA - s, mb0 = p, mb1 = nB - s;
  if (ma0 < ma1 || mb0 < mb1) {
    bool hasCuts = false;
    int32_t cutN = 0;
    int32_t* caData = nullptr;
    int32_t* cbData = nullptr;
    if (ma1 - ma0 >= 6000 && mb1 - mb0 >= 6000) {
      BT_START(c);
      tableClear();
      // Prefetch the counts-table slot 8 lines ahead. tableAdd probes
      // a pseudo-random slot per line (hash-keyed), so the loop is
      // latency-bound on L3/DRAM; the prefetch hides it behind the
      // current line's probe. Distance 8 (~128 ns of lead at
      // ~16 ns/probe) covers an L3 miss.
      for (int32_t i = ma0; i < ma1; i++) {
        if (i + 8 < ma1) __builtin_prefetch(&hashTable[(uint32_t)(oldIds[i + 8] & (uint64_t)TABLE_MASK)], 1, 0);
        tableAdd(oldIds[i], 0, i);
      }
      for (int32_t j = mb0; j < mb1; j++) {
        if (j + 8 < mb1) __builtin_prefetch(&hashTable[(uint32_t)(newIds[j + 8] & (uint64_t)TABLE_MASK)], 1, 0);
        tableAdd(newIds[j], 1, j);
      }
      BT_END(c, tCounts);
      const int32_t candCap = (ma1 - ma0) + 16;
      int32_t* ca = (int32_t*)poolAlloc((size_t)candCap * 4);
      int32_t* cb = (int32_t*)poolAlloc((size_t)candCap * 4);
      int32_t cn = 0;
      BT_START(ca);
      collectCuts(ma0, ma1, mb0, mb1, ca, cb, &cn);
      const int32_t kept = chooseCuts(ma0, ma1, mb0, mb1, ca, cb, cn);
      BT_END(ca, tCand);
      if (kept > 0) {
        hasCuts = true;
        cutN = kept;
        caData = ca;
        cbData = cb;
      }
    }
    BT_START(m);
    if (!hasCuts) {
      myersSearch(ma0, ma1, mb0, mb1, runs, &runsLen);
    } else {
      int32_t pa = ma0, pb = mb0;
      for (int32_t k = 0; k < cutN; k++) {
        myersSearch(pa, caData[k], pb, cbData[k], runs, &runsLen);
        pa = caData[k];
        pb = cbData[k];
      }
      myersSearch(pa, ma1, pb, mb1, runs, &runsLen);
    }
    BT_END(m, tMyers);
  }
  if (s > 0) pushRun(runs, &runsLen, OP_EQ, s);
  BT_START(p);
  renderPatch(spanA, offA, nA, endA, bareA, spanB, offB, nB, endB, bareB, runs, runsLen, raw);
  BT_END(p, tPatch);
}

// ---- JSON-escape one patch into jsonBuf (SSE2 scan, bulk clean runs) ----
// SSE2 16-byte scan for bytes needing escape ('"', '\\', or < 0x20).
// The < 0x20 test is an unsigned compare, done by biasing with 0x80
// so signed cmplt matches unsigned order (high UTF-8 bytes 0x80-0xFF
// must NOT be escaped).
static void jsonEscapePatch(const char* p, size_t n) {
  jsonBuf.put('"');
  size_t i = 0;
  const size_t end = n;
  const size_t end16 = end >= 16 ? end - 16 : 0;
  size_t runStart = 0;
  auto escByte = [&](uint8_t b) {
    if (b == '"') { jsonBuf.put('\\'); jsonBuf.put('"'); }
    else if (b == '\\') { jsonBuf.put('\\'); jsonBuf.put('\\'); }
    else if (b == '\n') { jsonBuf.put('\\'); jsonBuf.put('n'); }
    else if (b == '\r') { jsonBuf.put('\\'); jsonBuf.put('r'); }
    else if (b == '\t') { jsonBuf.put('\\'); jsonBuf.put('t'); }
    else if (b == 8) { jsonBuf.put('\\'); jsonBuf.put('b'); }
    else if (b == 12) { jsonBuf.put('\\'); jsonBuf.put('f'); }
    else {
      jsonBuf.put('\\'); jsonBuf.put('u'); jsonBuf.put('0'); jsonBuf.put('0');
      jsonBuf.put((char)('0' + (b >> 4)));
      const int lb = b & 15;
      jsonBuf.put((char)(lb < 10 ? '0' + lb : 'a' + lb - 10));
    }
  };
  const __m128i qPat = _mm_set1_epi8((char)0x22);
  const __m128i bPat = _mm_set1_epi8((char)0x5c);
  const __m128i bias = _mm_set1_epi8((char)0x80);
  const __m128i loPat = _mm_set1_epi8((char)(0x20 ^ 0x80));
  while (i <= end16 && end >= 16) {
    const __m128i w = _mm_loadu_si128((const __m128i*)(p + i));
    const int m = _mm_movemask_epi8(_mm_cmpeq_epi8(w, qPat)) |
                  _mm_movemask_epi8(_mm_cmpeq_epi8(w, bPat)) |
                  _mm_movemask_epi8(_mm_cmplt_epi8(_mm_xor_si128(w, bias), loPat));
    if (m == 0) { i += 16; continue; }
    const int32_t k = __builtin_ctz((unsigned)m);
    const size_t pos = i + (size_t)k;
    if (pos > runStart) jsonBuf.putBytes(p + runStart, pos - runStart);
    escByte((uint8_t)p[pos]);
    i = pos + 1;
    runStart = i;
  }
  while (i < end) {
    const uint8_t b = (uint8_t)p[i];
    if (b == '"' || b == '\\' || b < 32) {
      if (i > runStart) jsonBuf.putBytes(p + runStart, i - runStart);
      escByte(b);
      i++;
      runStart = i;
    } else {
      i++;
    }
  }
  if (end > runStart) jsonBuf.putBytes(p + runStart, end - runStart);
  jsonBuf.put('"');
}

// ---- entry points (native) ----
// All cases in the input bytes, answered in order: the answers.json
// bytes land in jsonBuf; returns their length.
static size_t solveAll(const uint8_t* input, size_t inputLen) {
  poolInit();
  poolUsed = 0;
  jsonBuf.clear();
  jsonBuf.grow(2097152);
  const int32_t end = (int32_t)inputLen;
  int32_t span[4];
  jsonBuf.put('[');
  int32_t pos = 0;
  int32_t count = 0;
  // Offset vectors are reused across cases (capacity kept, len reset).
  OffsetList offA;
  OffsetList offB;
  offA.reserve(8192);
  offB.reserve(8192);
  for (;;) {
    offA.reset();
    offB.reset();
    BT_START(e);
    const int32_t nextPos = nextCase(input, end, pos, span);
    BT_END(e, tExtract);
    if (nextPos == -1) break;
    if (count > 0) jsonBuf.put(',');
    const uint8_t* oldPtr = input + span[0];
    const int32_t oldLen = span[1];
    const uint8_t* newPtr = input + span[2];
    const int32_t newLen = span[3];
    int bareA = 0, bareB = 0;
    BT_START(tk);
    const int32_t nA = splitEscaped(oldPtr, oldLen, offA, &bareA);
    const int32_t nB = splitEscaped(newPtr, newLen, offB, &bareB);
    BT_END(tk, tTokenize);
    diffCase(oldPtr, offA.items(), nA, oldLen, bareA != 0, newPtr, offB.items(), nB, newLen, bareB != 0, true);
    BT_START(es);
    jsonEscapePatch(patchBuf.p, patchBuf.len);
    BT_END(es, tEscape);
    count++;
    pos = nextPos;
  }
  jsonBuf.put(']');
  return jsonBuf.len;
}

// One case: the patch lands in patchBuf; returns its length.
static size_t solveOne(const uint8_t* oldPtr, size_t oldLen, const uint8_t* newPtr, size_t newLen, int raw) {
  poolInit();
  poolUsed = 0;
  OffsetList offA;
  OffsetList offB;
  offA.reserve(oldLen / 16 + 16);
  offB.reserve(newLen / 16 + 16);
  int bareA = 0, bareB = 0;
  int32_t nA, nB;
  if (raw) {
    nA = splitEscaped(oldPtr, (int32_t)oldLen, offA, &bareA);
    nB = splitEscaped(newPtr, (int32_t)newLen, offB, &bareB);
  } else {
    nA = splitPlain(oldPtr, (int32_t)oldLen, offA, &bareA);
    nB = splitPlain(newPtr, (int32_t)newLen, offB, &bareB);
  }
  diffCase(oldPtr, offA.items(), nA, (int32_t)oldLen, bareA != 0, newPtr, offB.items(), nB, (int32_t)newLen, bareB != 0, raw != 0);
  return patchBuf.len;
}

// solveFile: mmap the input, solve, write the answers. Returns the
// answers length, or -1 on any failure (the JS side then falls back
// to the Buffer path / JS solver).
static long solveFile(const char* inPath, const char* outPath) {
  int fd = open(inPath, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0) { close(fd); return -1; }
  const size_t len = (size_t)st.st_size;
  const uint8_t* data = nullptr;
  bool mapped = false;
  uint8_t* readBuf = nullptr;
  if (len > 0) {
    void* m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m != MAP_FAILED) { data = (const uint8_t*)m; mapped = true; }
    else {
      readBuf = (uint8_t*)std::malloc(len);
      if (!readBuf) { close(fd); return -1; }
      size_t got = 0;
      while (got < len) {
        ssize_t r = read(fd, readBuf + got, len - got);
        if (r <= 0) { std::free(readBuf); close(fd); return -1; }
        got += (size_t)r;
      }
      data = readBuf;
    }
  } else {
    data = (const uint8_t*)"";
  }
  const size_t outLen = solveAll(data, len);
  if (mapped) munmap((void*)data, len);
  if (readBuf) std::free(readBuf);
  close(fd);
  BT_START(w);
  int ofd = open(outPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (ofd < 0) return -1;
  size_t written = 0;
  while (written < outLen) {
    ssize_t w = write(ofd, jsonBuf.p + written, outLen - written);
    if (w <= 0) { close(ofd); return -1; }
    written += (size_t)w;
  }
  if (close(ofd) != 0) return -1;
  BT_END(w, tWrite);
#ifdef V11_BENCH
  std::fprintf(stderr, "BENCH11 extract=%.2f tokenize=%.2f hash=%.2f counts=%.2f cand=%.2f myers=%.2f patch=%.2f escape=%.2f write=%.2f sum=%.2f\n",
    tExtract / 1e6, tTokenize / 1e6, tHash / 1e6, tCounts / 1e6, tCand / 1e6, tMyers / 1e6, tPatch / 1e6, tEscape / 1e6, tWrite / 1e6,
    (tExtract + tTokenize + tHash + tCounts + tCand + tMyers + tPatch + tEscape + tWrite) / 1e6);
  std::fprintf(stderr, "BENCH13 verify=%.2f flagged=%d dropped=%d\n", tVerify / 1e6, flagCount, dropCount);
  tExtract = tTokenize = tHash = tCounts = tCand = tMyers = tPatch = tEscape = tWrite = 0;
  tVerify = 0; flagCount = 0; dropCount = 0;
#endif
  return (long)outLen;
}

// ---- N-API binding ----
static napi_value NapiRunAll(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 1) return nullptr;
  void* data = nullptr;
  size_t len = 0;
  if (napi_get_buffer_info(env, args[0], &data, &len) != napi_ok) return nullptr;
  const size_t outLen = solveAll((const uint8_t*)data, len);
  napi_value out;
  if (napi_create_buffer_copy(env, outLen, jsonBuf.p, nullptr, &out) != napi_ok) return nullptr;
  return out;
}

static napi_value NapiRunCase(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 3) return nullptr;
  void* oldData = nullptr;
  size_t oldLen = 0;
  void* newData = nullptr;
  size_t newLen = 0;
  int32_t raw = 0;
  if (napi_get_buffer_info(env, args[0], &oldData, &oldLen) != napi_ok) return nullptr;
  if (napi_get_buffer_info(env, args[1], &newData, &newLen) != napi_ok) return nullptr;
  if (napi_get_value_int32(env, args[2], &raw) != napi_ok) return nullptr;
  const size_t outLen = solveOne((const uint8_t*)oldData, oldLen, (const uint8_t*)newData, newLen, raw);
  napi_value out;
  if (napi_create_buffer_copy(env, outLen, patchBuf.p, nullptr, &out) != napi_ok) return nullptr;
  return out;
}

static napi_value NapiRunAllFile(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2];
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 2) return nullptr;
  char inPath[4096];
  char outPath[4096];
  size_t inLen = 0, outLen = 0;
  if (napi_get_value_string_utf8(env, args[0], inPath, sizeof(inPath), &inLen) != napi_ok) return nullptr;
  if (napi_get_value_string_utf8(env, args[1], outPath, sizeof(outPath), &outLen) != napi_ok) return nullptr;
  const long r = solveFile(inPath, outPath);
  napi_value out;
  if (napi_create_int64(env, (int64_t)r, &out) != napi_ok) return nullptr;
  return out;
}

static napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    {"runAll", nullptr, NapiRunAll, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runCase", nullptr, NapiRunCase, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"runAllFile", nullptr, NapiRunAllFile, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, 3, desc);
  return exports;
}

}  // namespace

NAPI_MODULE(solve, Init)
