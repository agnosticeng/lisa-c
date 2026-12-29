// lisa-core: what the kernels use of Metal's tensors, matmul2d and simdgroup matrices. matmul2d runs on RDNA4's matrix
// instructions where its shape and types allow, else, or with CL_PLAIN, as plain fp32 sums, which they are held to.
#pragma once

constexpr __constant size_t dynamic_extent = ~(size_t)0;
template <typename I, size_t... E> struct extents {
    I d[sizeof...(E)];
    constexpr extents() : d{(I)E...} {}
    template <typename X, typename... Y> constexpr extents(X x, Y... y) : d{(I)x, (I)y...} {}
    constexpr I extent(size_t i) const __generic { return d[i]; }
};
template <typename I, int N> struct cl_dextents;
template <typename I> struct cl_dextents<I, 1> { using type = extents<I, dynamic_extent>; };
template <typename I> struct cl_dextents<I, 2> { using type = extents<I, dynamic_extent, dynamic_extent>; };
template <typename I, int N> using dextents = typename cl_dextents<I, N>::type;
struct tensor_inline {};
// Element (x, y) at p[y * stride + x], y < rows: rows past the end read as zeros and are not stored
template <typename T, typename E = dextents<int, 2>, typename How = tensor_inline> struct tensor {
    T *p; int stride, rows;
    tensor(T *at, E e, array<int, 2> s) : p(at), stride(s[1]), rows((int)e.extent(1)) {}
    tensor(T *at, int s, int r) : p(at), stride(s), rows(r) {}
    template <size_t X, size_t Y> tensor slice(int x, int y) const __generic { return tensor(p + (long)y * stride + x, stride, Y == dynamic_extent || rows - y < (int)Y ? rows - y : (int)Y); }
    float at(int x, int y) const __generic { return y < rows ? (float)p[(long)y * stride + x] : 0.f; }
};

struct matmul2d_descriptor { enum class mode { multiply, multiply_accumulate }; };
constexpr ulong matmul2d_descriptor(int M, int N, int K, bool tl = false, bool tr = false, bool relaxed = false,
                                    enum matmul2d_descriptor::mode m = matmul2d_descriptor::mode::multiply) {
    return (ulong)M | (ulong)N << 16 | (ulong)K << 32 | (ulong)tl << 48 | (ulong)tr << 49 | (ulong)(m == matmul2d_descriptor::mode::multiply_accumulate) << 50;
}
template <int S> struct execution_simdgroups { enum { simdgroups = S }; };
typedef execution_simdgroups<1> execution_simdgroup;
// The part of an M x N matrix a thread holds, laid out as the matrix instruction's result (measured on a gfx1201): of a
// 16 x 16 block lane l holds column l % 16, rows 8 (l / 16) + 0..7. The blocks, in rows of them, go round the S simdgroups.
template <typename T, int M, int N, int S> struct cl_part {
    enum { across = (N + 15) / 16, blocks = (M + 15) / 16 * across, held = (blocks + S - 1) / S, capacity = held * 8 };
    T v[capacity] __attribute__((aligned(32)));
    static uint block(uint i) { return i / 8 * S + (S > 1 ? (uint)(get_local_id(0) >> 5) % S : 0); }
    static int row(uint i) { return (int)(block(i) / across * 16 + (cl_lane() >> 4) * 8 + i % 8); }
    static int column(uint i) { return (int)(block(i) % across * 16 + cl_lane() % 16); }
    constexpr ushort get_capacity() const __generic { return capacity; }
    bool is_valid_element(uint i) const __generic { return row(i) < M && column(i) < N; }
    array<int, 2> get_multidimensional_index(uint i) const __generic { return array<int, 2>{{column(i), row(i)}}; }
    __generic T &operator[](size_t i) __generic { return v[i]; }
    template <typename Out> void store(Out o) const __generic {
        for (uint i = 0; i < capacity; i++) if (is_valid_element(i) && row(i) < o.rows) o.p[(long)row(i) * o.stride + column(i)] = v[i];
    }
};

// Eight elements in fp16 or bf16: bf16 and 8-bit integers are exact in bf16, half in fp16; a bf16 beside a half goes to
// fp16, exact between 2^-14 and 65504.
typedef __bf16 cl_b8 __attribute__((ext_vector_type(8)));
typedef short cl_s8 __attribute__((vector_size(16)));
template <int K> struct cl_kind { enum { value = K }; };
#define CL_EIGHT(S)                                                                                                    \
    inline cl_kind<2> cl_kind_of(S const half *); inline cl_kind<1> cl_kind_of(S const bfloat *);                   \
    inline cl_kind<1> cl_kind_of(S const char *); inline cl_kind<1> cl_kind_of(S const uchar *);                    \
    inline cl_kind<0> cl_kind_of(S const float *);                                                                    \
    inline void cl_load8(S const half *p, __private half8 &o) { o = *(S const half8 *)p; }                             \
    inline void cl_load8(S const bfloat *p, __private cl_b8 &o) { o = *(S const cl_b8 *)p; }                         \
    inline void cl_load8(S const bfloat *p, __private half8 &o) { o = convert_half8(as_float8(convert_uint8(*(S const ushort8 *)p) << 16)); } \
    inline void cl_load8(S const char *p, __private cl_b8 &o) { o = __builtin_convertvector(convert_float8(*(S const char8 *)p), cl_b8); } \
    inline void cl_load8(S const uchar *p, __private cl_b8 &o) { o = __builtin_convertvector(convert_float8(*(S const uchar8 *)p), cl_b8); } \
    inline void cl_load8(S const char *p, __private half8 &o) { o = convert_half8(*(S const char8 *)p); }              \
    inline void cl_load8(S const uchar *p, __private half8 &o) { o = convert_half8(*(S const uchar8 *)p); }
CL_EIGHT(__global) CL_EIGHT(__local)
inline float8 cl_mma(half8 a, half8 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
inline float8 cl_mma(cl_b8 a, cl_b8 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12((cl_s8)a, (cl_s8)b, c); }
inline void cl_put(__private half8 &v, int e, float x) { v[e] = (half)x; }
inline void cl_put(__private cl_b8 &v, int e, float x) { v[e] = (bfloat)x; }
template <bool C, typename A, typename B> struct cl_if { typedef A type; };
template <typename A, typename B> struct cl_if<false, A, B> { typedef B type; };

template <ulong Desc, typename Exec> struct matmul2d {
    enum { M = Desc & 0xFFFF, N = Desc >> 16 & 0xFFFF, K = Desc >> 32 & 0xFFFF, TR = Desc >> 49 & 1, ADD = Desc >> 50 & 1, S = Exec::simdgroups };
    template <typename A, typename B, typename T> cl_part<T, M, N, S> get_destination_cooperative_tensor() const __generic { return cl_part<T, M, N, S>(); }
    // Operand line `line` (a row of a, a column of b) from input k on
    template <typename V, typename X> static V eight(X x, bool along, int line, int k) {
        V v = (V)(0);
        if (along) { if (line < x.rows) cl_load8(x.p + (long)line * x.stride + k, v); }
        else for (int e = 0; e < 8; e++) if (k + e < x.rows) cl_put(v, e, (float)x.p[(long)(k + e) * x.stride + line]);
        return v;
    }
    template <typename A, typename B, typename D> void run(A a, B b, __private D &d) const __generic {
        enum { KA = decltype(cl_kind_of(a.p))::value, KB = decltype(cl_kind_of(b.p))::value };
#ifndef CL_PLAIN
        if constexpr (KA && KB && K % 16 == 0 && N % 16 == 0) {
            typedef typename cl_if<KA == 2 || KB == 2, half8, cl_b8>::type V;
            const int lane = (int)cl_lane(), half_k = (lane >> 4) * 8, line = lane & 15;
            float8 c[D::held];
#pragma unroll
            for (uint h = 0; h < D::held; h++) c[h] = ADD ? *(__private float8 *)(d.v + 8 * h) : (float8)(0.f);
#pragma unroll
            for (int k = 0; k < K; k += 16) {
                if constexpr (S == 1) { // each operand block once
                    V x[(M + 15) / 16], y[D::across];
#pragma unroll
                    for (int i = 0; i < (M + 15) / 16; i++) x[i] = eight<V>(a, true, 16 * i + line, k + half_k);
#pragma unroll
                    for (int i = 0; i < D::across; i++) y[i] = eight<V>(b, TR, 16 * i + line, k + half_k);
#pragma unroll
                    for (uint h = 0; h < D::held; h++) c[h] = cl_mma(x[h / D::across], y[h % D::across], c[h]);
                } else {
#pragma unroll
                    for (uint h = 0; h < D::held; h++) {
                        const int at = (int)D::block(8 * h);
                        if (at < D::blocks) c[h] = cl_mma(eight<V>(a, true, at / D::across * 16 + line, k + half_k), eight<V>(b, TR, at % D::across * 16 + line, k + half_k), c[h]);
                    }
                }
            }
#pragma unroll
            for (uint h = 0; h < D::held; h++) *(__private float8 *)(d.v + 8 * h) = c[h];
            return;
        }
#endif
        for (uint i = 0; i < D::capacity; i++) {
            if (!d.is_valid_element(i)) continue;
            const int y = D::row(i), x = D::column(i);
            float s = 0;
            for (int k = 0; k < K; k++) s += a.at(k, y) * (TR ? b.at(k, x) : b.at(x, k));
            d.v[i] = ADD ? d.v[i] + s : s;
        }
    }
};

// 8 x 8 matrices over a simdgroup: lane l holds elements (row, column) and (row, column + 1) of sgmatrix::lane_map
template <typename T, int R, int C> struct simdgroup_matrix {
    vec<T, 2> v;
    __private vec<T, 2> &thread_elements() __private { return v; }
};
inline uint cl_lane_of(uint r, uint c) { return (r >> 2) << 4 | (r & 3) << 1 | (c >> 2) << 3 | ((c >> 1) & 1); }
template <typename D, typename A, typename B, typename C>
inline void simdgroup_multiply_accumulate(__private D &d, __private A &a, __private B &b, __private C &c) {
    const uint l = cl_lane(), r = (l >> 4) << 2 | ((l >> 1) & 3), col = ((l >> 3) & 1) << 2 | (l & 1) << 1;
    const float2 av = make_float2(a.v), bv = make_float2(b.v);
    float2 s = make_float2(c.v);
    for (uint k = 0; k < 8; k += 2) {
        const float2 x = lane_shuffle(av, cl_lane_of(r, k));
        s += x.x * lane_shuffle(bv, cl_lane_of(k, col)) + x.y * lane_shuffle(bv, cl_lane_of(k + 1, col));
    }
    d.v = s;
}
