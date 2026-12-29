// lisa-core: what the kernels use of the Metal library, in C++ for OpenCL (clang -x clcpp, the amdgcn target). msl.c
// rewrites what a header cannot: attributes, a kernel's parameters, vector constructors (T4(...) to cl_T4(...)).
#pragma once
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef char int8_t; typedef uchar uint8_t; typedef short int16_t; typedef ushort uint16_t;
typedef int int32_t; typedef uint uint32_t; typedef long int64_t; typedef ulong uint64_t;
typedef __bf16 bfloat;
typedef __bf16 bfloat2 __attribute__((ext_vector_type(2)));
typedef __bf16 bfloat3 __attribute__((ext_vector_type(3)));
typedef __bf16 bfloat4 __attribute__((ext_vector_type(4)));

template <typename T> struct cl_type { using type = T; };
template <typename T> struct cl_type<const T> { using type = T; };
template <typename T> struct cl_type<__private T> { using type = T; };
template <typename T> struct cl_type<const __private T> { using type = T; };

// Vector constructors: a scalar to every lane, a vector converted lane by lane, or the lanes themselves
#define CL_VEC(T, E, N)                                                                            \
    template <typename S> inline T make_##T(S s) {                                                   \
        if constexpr (cl_lanes<S>::n == 1) return (T)((E)s);                                       \
        else return __builtin_convertvector(s, T);                                                  \
    }
template <typename T> struct cl_lanes { enum { n = 1 }; };
#define CL_LANES(E) template <> struct cl_lanes<E##2> { enum { n = 2 }; }; template <> struct cl_lanes<E##3> { enum { n = 3 }; }; \
    template <> struct cl_lanes<E##4> { enum { n = 4 }; };
CL_LANES(char) CL_LANES(uchar) CL_LANES(short) CL_LANES(ushort) CL_LANES(int) CL_LANES(uint) CL_LANES(long) CL_LANES(ulong)
CL_LANES(half) CL_LANES(float) CL_LANES(bfloat)
#define CL_E(E)                                                                                    \
    CL_VEC(E##2, E, 2) CL_VEC(E##3, E, 3) CL_VEC(E##4, E, 4)                                     \
    template <typename X, typename Y> inline E##2 make_##E##2(X x, Y y) { return (E##2)((E)x, (E)y); } \
    template <typename X, typename Y, typename Z> inline E##3 make_##E##3(X x, Y y, Z z) { return (E##3)((E)x, (E)y, (E)z); } \
    template <typename X, typename Y, typename Z, typename W> inline E##4 make_##E##4(X x, Y y, Z z, W w) { return (E##4)((E)x, (E)y, (E)z, (E)w); } \
    template <typename X, typename Y> inline E##4 make_##E##4(X x, Y y) { return (E##4)(make_##E##2(x), make_##E##2(y)); }
CL_E(char) CL_E(uchar) CL_E(short) CL_E(ushort) CL_E(int) CL_E(uint) CL_E(long) CL_E(ulong) CL_E(half) CL_E(float) CL_E(bfloat)

template <typename T, typename S> inline T bits_as(S s) { union { S s; T t; } u; u.s = s; return u.t; } // __builtin_astype fails in templates
inline uint popcount(uint v) { return (uint)__builtin_popcount(v); }
template <typename T> inline T cl_select(T a, T b, bool c) { return c ? b : a; }
// a vector of booleans is a mask, all bits of a true lane set
inline int4 make_bool4(bool x, bool y, bool z, bool w) { return (int4)(-(int)x, -(int)y, -(int)z, -(int)w); }
template <typename T> inline T cl_select(T a, T b, int4 c) { T r; r.x = c.x ? b.x : a.x; r.y = c.y ? b.y : a.y; r.z = c.z ? b.z : a.z; r.w = c.w ? b.w : a.w; return r; }
template <typename T, typename S> inline T convert_to(S s) { // T(s)
    if constexpr (cl_lanes<T>::n > 1 && cl_lanes<S>::n == cl_lanes<T>::n) return __builtin_convertvector(s, T);
    else return (T)s;
}
template <typename T> struct copy_of : T { // a struct's copy, from any memory
    copy_of(const __constant T &s) { for (uint i = 0; i < sizeof(T) / 4; i++) ((__generic uint *)this)[i] = ((const __constant uint *)&s)[i]; }
    copy_of(const __generic T &s) { for (uint i = 0; i < sizeof(T) / 4; i++) ((__generic uint *)this)[i] = ((const __generic uint *)&s)[i]; }
};
template <typename T, T V> struct integral_constant { static constexpr __constant T value = V; constexpr operator T() const __generic { return V; } };
#define select cl_select
template <typename T> inline T cl_abs(T x) { return max(x, (T)-x); } // OpenCL's abs is of integers, its result unsigned
#define abs cl_abs

// Three packed values, without the fourth's padding; a fixed array
template <typename E, typename V> struct cl_packed3 {
    E x, y, z;
    cl_packed3() = default;
    cl_packed3(V v) : x(v.x), y(v.y), z(v.z) {}
    operator V() const __generic { V r; r.x = x; r.y = y; r.z = z; return r; }
    operator V() const __constant { V r; r.x = x; r.y = y; r.z = z; return r; }
    E operator[](int i) const __generic { return i == 0 ? x : i == 1 ? y : z; }
    E operator[](int i) const __constant { return i == 0 ? x : i == 1 ? y : z; }
};
template <typename E, typename V> struct cl_packed4 {
    E x, y, z, w;
    cl_packed4() = default;
    cl_packed4(V v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
    operator V() const __generic { V r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
    operator V() const __constant { V r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
};
typedef cl_packed4<float, float4> packed_float4;
inline float4 make_float4(cl_packed4<float, float4> v) { return (float4)(v.x, v.y, v.z, v.w); }
 typedef cl_packed4<uint, uint4> packed_uint4;
typedef cl_packed3<float, float3> packed_float3; typedef cl_packed3<uint, uint3> packed_uint3; typedef cl_packed3<int, int3> packed_int3;
template <typename T, int N> struct cl_vec { typedef T type __attribute__((ext_vector_type(N))); };
template <typename T, int N> using vec = typename cl_vec<T, N>::type;
template <typename A, typename B> struct is_same { static constexpr __constant bool value = false; };
template <typename A> struct is_same<A, A> { static constexpr __constant bool value = true; };
template <typename A, typename B> constexpr __constant bool is_same_v = is_same<A, B>::value;
template <typename T> struct numeric_limits { static constexpr float infinity() { return INFINITY; } };
struct simd_vote { typedef uint vote_t; };
template <typename T, size_t N> struct array {
    T v[N];
    constexpr __generic T &operator[](size_t i) __generic { return v[i]; }
    constexpr const __generic T &operator[](size_t i) const __generic { return v[i]; }
    constexpr const __constant T &operator[](size_t i) const __constant { return v[i]; }
};

// The library's two precisions
namespace fast {
#define CL_FAST(f) template <typename T> inline T f(T x) { return ::native_##f(x); }
CL_FAST(exp) CL_FAST(exp2) CL_FAST(log) CL_FAST(log2) CL_FAST(sin) CL_FAST(cos) CL_FAST(sqrt)
}
namespace precise {
#define CL_PRECISE(f) template <typename T> inline T f(T x) { return ::f(x); }
CL_PRECISE(exp) CL_PRECISE(log) CL_PRECISE(tanh) CL_PRECISE(sin) CL_PRECISE(cos) CL_PRECISE(sqrt) CL_PRECISE(rint)
template <typename T> inline T divide(T a, T b) { return a / b; }
}

// Positions: groups of (threads, 1, 1), 32 threads a simdgroup in their order
inline uint3 at_group_position() { return (uint3)((uint)get_group_id(0), (uint)get_group_id(1), (uint)get_group_id(2)); }
inline uint3 at_thread_position() { return (uint3)((uint)get_global_id(0), (uint)get_global_id(1), (uint)get_global_id(2)); }
inline uint3 at_group_count() { return (uint3)((uint)get_num_groups(0), (uint)get_num_groups(1), (uint)get_num_groups(2)); }
inline uint3 at_thread_count() { return (uint3)((uint)get_global_size(0), (uint)get_global_size(1), (uint)get_global_size(2)); }
inline uint3 at_thread_index_in_group() { return (uint3)((uint)get_local_id(0)); }
inline uint3 at_lane_index() { return (uint3)((uint)(get_local_id(0) & 31)); }
inline uint3 at_subgroup_index() { return (uint3)((uint)(get_local_id(0) >> 5)); }
template <typename T> inline T cl_pos(uint3 v) {
    if constexpr (cl_lanes<T>::n == 3) return __builtin_convertvector(v, T);
    else if constexpr (cl_lanes<T>::n == 2) return __builtin_convertvector(v.xy, T);
    else return (T)v.x;
}

template <typename T> inline T group_position() { return cl_pos<T>(at_group_position()); }
template <typename T> inline T thread_position() { return cl_pos<T>(at_thread_position()); }
template <typename T> inline T group_count() { return cl_pos<T>(at_group_count()); }
template <typename T> inline T thread_count() { return cl_pos<T>(at_thread_count()); }
template <typename T> inline T thread_index_in_group() { return cl_pos<T>(at_thread_index_in_group()); }
template <typename T> inline T lane_index() { return cl_pos<T>(at_lane_index()); }
template <typename T> inline T subgroup_index() { return cl_pos<T>(at_subgroup_index()); }

// A kernel: its group's threads are the launch's (hsa.c); LAUNCH, after its positions, waits for the launches before it.
#define KERNEL kernel __attribute__((reqd_work_group_size(GROUP_THREADS, 1, 1))) void
#define LAUNCH launch_chain launched

// Barriers and atomics

// every atomic relaxed, as the kernels ask; the fences between them are the strongest
#define CL_ATOMIC(op, ...) __opencl_atomic_##op(__VA_ARGS__, __ATOMIC_RELAXED, __OPENCL_MEMORY_SCOPE_DEVICE)
#define atomic_store_explicit(p, v, o) CL_ATOMIC(store, p, v)
#define atomic_load_explicit(p, o) CL_ATOMIC(load, p)
#define atomic_exchange_explicit(p, v, o) CL_ATOMIC(exchange, p, v)
#define atomic_fetch_add_explicit(p, v, o) CL_ATOMIC(fetch_add, p, v)
#define atomic_fetch_or_explicit(p, v, o) CL_ATOMIC(fetch_or, p, v)
#define atomic_fetch_max_explicit(p, v, o) CL_ATOMIC(fetch_max, p, v)
#define card_fence() __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent") // the card alone: the default, the whole system, writes its cache back

// A chained launch (hsa.c): the GPU starts a kernel while the one before runs, and its groups wait here until all the
// groups launched before them are done, which costs less than the queue's own barrier (Radiance's r4d_chain.h). The
// record lies before the arguments: the count to wait for, the counter. The wait has an end: a group that never came
// must not hold the GPU. What every lane shares loads through the scalar cache, which no fence empties.
struct launch_chain {
    launch_chain() {
        const __constant ulong *r = (const __constant ulong *)__builtin_amdgcn_kernarg_segment_ptr() - 8;
        const ulong until = r[0];
        if (!until) return;
        if (get_local_id(0) == 0) {
            __global atomic_ulong *n = (__global atomic_ulong *)r[1];
            for (uint polls = 0; polls < 1u << 26 && CL_ATOMIC(load, n) < until; polls++) __builtin_amdgcn_s_sleep(1);
        }
        barrier(0);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __asm__ volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
    }
    ~launch_chain() {
        const __constant ulong *r = (const __constant ulong *)__builtin_amdgcn_kernarg_segment_ptr() - 8;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        barrier(0);
        if (get_local_id(0) == 0) CL_ATOMIC(fetch_add, (__global atomic_ulong *)r[1], 1ul);
    }
};

// Across a simdgroup
#define lane_ballot(x) __builtin_amdgcn_ballot_w32(x)
template <typename T> inline T lanes_before(T x) {
    if constexpr (cl_lanes<T>::n == 4) { // by component: (T)(a, b, c, d) of a template's T is the comma operator
        T r; r.x = sub_group_scan_exclusive_add(x.x); r.y = sub_group_scan_exclusive_add(x.y); r.z = sub_group_scan_exclusive_add(x.z); r.w = sub_group_scan_exclusive_add(x.w);
        return r;
    } else return sub_group_scan_exclusive_add(x);
}
#define any_lane(x) (sub_group_any((int)(x)) != 0)
#define all_lanes(x) (sub_group_all((int)(x)) != 0)

inline uint cl_lane() { return (uint)(get_local_id(0) & 31); }
inline uint cl_shuffle32(uint x, uint from) { // lane `from`'s x: its 16 lanes' and the other 16's pick, then the right one
    const uint a = __builtin_amdgcn_permlane16_var(x, x, from & 15, true, false), b = __builtin_amdgcn_permlanex16_var(x, x, from & 15, true, false);
    uint r = ((from ^ cl_lane()) & 16) ? b : a;
    __asm__ volatile("" : "+v"(r)); // clang 21 sinks permlane16_var into a branch that needs its result, where the lanes it reads are off
    return r;
}
template <typename T> inline T lane_shuffle(T x, uint from) {
    if constexpr (sizeof(T) == 1) return bits_as<T>((uchar)cl_shuffle32(bits_as<uchar>(x), from));
    else if constexpr (sizeof(T) == 2) return bits_as<T>((ushort)cl_shuffle32(bits_as<ushort>(x), from));
    else {
        union { T t; uint w[sizeof(T) / 4]; } u; u.t = x;
        for (uint i = 0; i < sizeof(T) / 4; i++) u.w[i] = cl_shuffle32(u.w[i], from);
        return u.t;
    }
}
template <typename T> inline T lane_shuffle_xor(T x, uint mask) { return lane_shuffle(x, cl_lane() ^ mask); }
template <typename T> inline T lane_shuffle_up(T x, uint by) { return lane_shuffle(x, cl_lane() - by); }
template <typename T> inline T lane_broadcast(T x, uint from) { return lane_shuffle(x, from); }

#include "kernels/amd/common/matmul.h"
