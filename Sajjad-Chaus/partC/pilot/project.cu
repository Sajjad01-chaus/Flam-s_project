// I use these kernels for the Q4_K and Q6_K weights in the local Qwen checkpoint.
using Byte = unsigned char;

__device__ float half_value(const Byte* p) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(*(const unsigned short*)p));
    return v;
}

__device__ float weight(const Byte* p, int i, int stride) {
    if (stride == 210) {
        int lo = (p[i/128*64 + i%64] >> (4*(i/64%2))) & 15;
        int hi = (p[128 + i/128*32 + i%32] >> (2*(i/32%4))) & 3;
        return half_value(p+208) * (signed char)p[192+i/16] * (lo + 16*hi - 32);
    }
    const Byte* s = p+4;
    int g = i/32;
    int d = g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    int m = g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    int q = (p[16 + i/64*32 + i%32] >> (4*(g%2))) & 15;
    return half_value(p)*d*q - half_value(p+2)*m;
}

extern "C" __global__ void project(const Byte* w, const float* x, float* y,
                                    int rows, int cols, int batch, int stride) {
    constexpr int tile = 8;
    int i = threadIdx.x, row = blockIdx.x, start = blockIdx.y*tile;
    float sums[tile] = {};
    for (int k = 0; k < cols; k += 256) {
        float a = weight(w + ((long long)row*cols+k)/256*stride, i, stride);
        #pragma unroll
        for (int j = 0; j < tile; j++)
            if (start+j < batch) sums[j] += a*x[(start+j)*cols+k+i];
    }
    __shared__ float partial[tile][8];
    #pragma unroll
    for (int j = 0; j < tile; j++) {
        for (int h = 16; h; h >>= 1) sums[j] += __shfl_down_sync(0xffffffff, sums[j], h);
        if (i%32 == 0) partial[j][i/32] = sums[j];
    }
    __syncthreads();
    if (i < tile && start+i < batch) {
        float v = 0.f;
        for (int j = 0; j < 8; j++) v += partial[i][j];
        y[(start+i)*rows+row] = v;
    }
}
