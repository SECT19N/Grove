// Convolution and matrix kernels use Intel sub-groups: 16 work items run together and each one handles one output channel.
#ifdef SUBGROUPS
#define READ(p) as_float(intel_sub_group_block_read((const __global uint*)(p)))
#define SUBGROUP __attribute__((intel_reqd_sub_group_size(16)))

// Copies images into a frame of zeros. With spacing, zeros also go between the values.
__kernel void frame(__global const float* source, __global float* target, int height, int width, int top, int left, int spacing) {
    int x = (int) get_global_id(0) - left, y = (int) get_global_id(1) - top, plane = get_global_id(2);
    bool inside = x >= 0 && y >= 0 && x % spacing == 0 && y % spacing == 0 && x / spacing < width && y / spacing < height;
    target[(plane * get_global_size(1) + get_global_id(1)) * get_global_size(0) + get_global_id(0)] = inside ? source[(plane * height + y / spacing) * width + x / spacing] : 0.0f;
}

// Weights [filters, channels, terms] to [filters / 16, channels, terms, 16]. Mirrored ones belong to the gradient of the input, which swaps filters and channels.
__kernel void arrange(__global const float* source, __global float* target, int filters, int channels, int terms, int mirrored) {
    int lane = get_global_id(0), term = get_global_id(1), row = get_global_id(2), channel = row % channels, filter = row / channels * 16 + lane;
    float value = 0;
    if (filter < filters) {
        value = mirrored ? source[(channel * filters + filter) * terms + terms - 1 - term] : source[(filter * channels + channel) * terms + term];
    }
    target[(row * terms + term) * 16 + lane] = value;
}

// Gradients [batch, filters, height, width] to [batch, filters / 16, height, wide, 16].
__kernel void interleave(__global const float* source, __global float* target, int filters, int height, int width) {
    int lane = get_global_id(0), x = get_global_id(1), row = get_global_id(2), blocks = (filters + 15) / 16, wide = get_global_size(1);
    int y = row % height, block = row / height % blocks, image = row / height / blocks, filter = block * 16 + lane;
    target[(row * wide + x) * 16 + lane] = filter < filters && x < width ? source[((image * filters + filter) * height + y) * width + x] : 0.0f;
}

#ifdef KW
// POSITIONS outputs of one row are computed together from 16 neighbouring inputs.
SUBGROUP __kernel void convolve(__global const float* images, __global const float* weights, __global float* output, int channels, int frameHeight, int frameWidth, int filters, int height, int width) {
    int block = get_group_id(0), left = get_global_id(1) * POSITIONS, row = get_global_id(2), image = row / height, y = row % height;
    __global const float* source = images + (long) image * channels * frameHeight * frameWidth;
    __global const float* own = weights + (long) block * channels * KH * KW * 16;
    float sums[POSITIONS];
    for (int i = 0; i < POSITIONS; i++) sums[i] = 0;
    for (int channel = 0; channel < channels; channel++) {
        for (int ky = 0; ky < KH; ky++) {
            float line = READ(source + (channel * frameHeight + y * STRIDE + ky * DILATION) * frameWidth + left * STRIDE);
            __attribute__((opencl_unroll_hint(KW)))
            for (int kx = 0; kx < KW; kx++) {
                float weight = READ(own);
                own += 16;
                __attribute__((opencl_unroll_hint(POSITIONS)))
                for (int i = 0; i < POSITIONS; i++) sums[i] = mad(weight, intel_sub_group_shuffle(line, i * STRIDE + kx * DILATION), sums[i]);
            }
        }
    }
    int filter = block * 16 + get_sub_group_local_id(), count = min(POSITIONS, width - left);
    if (filter < filters) {
        __global float* target = output + ((long) (image * filters + filter) * height + y) * width + left;
        for (int i = 0; i < count; i++) target[i] = sums[i];
    }
}

// One sum per weight over some of the images. CHANNELS input channels are handled together, so that each gradient value is read less often.
SUBGROUP __kernel void compare(__global const float* images, __global const float* gradient, __global float* output, int channels, int frameHeight, int frameWidth, int blocks, int height, int wide, int batch) {
    int block = get_group_id(0), ky = get_global_id(1) % KH, first = get_global_id(1) / KH * CHANNELS, part = get_global_id(2), parts = get_global_size(2);
    float sums[CHANNELS * KW];
    for (int i = 0; i < CHANNELS * KW; i++) sums[i] = 0;
    for (int image = (long) batch * part / parts; image < (long) batch * (part + 1) / parts; image++) {
        for (int y = 0; y < height; y++) {
            __global const float* source = images + ((long) (image * channels + first) * frameHeight + y * STRIDE + ky * DILATION) * frameWidth;
            __global const float* own = gradient + ((long) (image * blocks + block) * height + y) * wide * 16;
            for (int left = 0; left < wide; left += POSITIONS) {
                float lines[CHANNELS];
                __attribute__((opencl_unroll_hint(CHANNELS)))
                for (int c = 0; c < CHANNELS; c++) lines[c] = first + c < channels ? READ(source + (long) c * frameHeight * frameWidth + left * STRIDE) : 0.0f;
                __attribute__((opencl_unroll_hint(POSITIONS)))
                for (int i = 0; i < POSITIONS; i++) {
                    float value = READ(own);
                    own += 16;
                    __attribute__((opencl_unroll_hint(CHANNELS)))
                    for (int c = 0; c < CHANNELS; c++) {
                        __attribute__((opencl_unroll_hint(KW)))
                        for (int kx = 0; kx < KW; kx++) sums[c * KW + kx] = mad(value, intel_sub_group_shuffle(lines[c], i * STRIDE + kx * DILATION), sums[c * KW + kx]);
                    }
                }
            }
        }
    }
    int filter = block * 16 + get_sub_group_local_id();
    for (int c = 0; c < CHANNELS && first + c < channels; c++) {
        for (int kx = 0; kx < KW; kx++) output[((((long) part * blocks * 16 + filter) * channels + first + c) * KH + ky) * KW + kx] = sums[c * KW + kx];
    }
}
#endif

// Matrices in frames whose sizes divide by 8 (rows) and 16 (inner and columns).
SUBGROUP __kernel void multiply(__global const float* left, __global const float* right, __global float* output, int inner, int columns, int rows, int width) {
    int column = get_group_id(0) * 16, top = get_global_id(1) * 8, lane = get_sub_group_local_id();
    float sums[8];
    for (int i = 0; i < 8; i++) sums[i] = 0;
    for (int k = 0; k < inner; k += 16) {
        float own[8];
        __attribute__((opencl_unroll_hint(8)))
        for (int i = 0; i < 8; i++) own[i] = READ(left + (long) (top + i) * inner + k);
        __attribute__((opencl_unroll_hint(16)))
        for (int j = 0; j < 16; j++) {
            float value = READ(right + (long) (k + j) * columns + column);
            __attribute__((opencl_unroll_hint(8)))
            for (int i = 0; i < 8; i++) sums[i] = mad(value, intel_sub_group_shuffle(own[i], j), sums[i]);
        }
    }
    if (column + lane < width) {
        for (int i = 0; i < 8 && top + i < rows; i++) output[(long) (top + i) * width + column + lane] = sums[i];
    }
}
#endif

#ifdef PAIR
__kernel void pair(__global const float* first, __global const float* second, __global float* output, int a0, int a1, int a2, int a3, int b0, int b1, int b2, int b3, int size1) {
    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2) % size1, w = get_global_id(2) / size1;
    float a = first[w * a0 + z * a1 + y * a2 + x * a3], b = second[w * b0 + z * b1 + y * b2 + x * b3];
    output[(get_global_id(2) * get_global_size(1) + y) * get_global_size(0) + x] = PAIR;
}
#endif

__kernel void limit(__global const float* values, __global float* output, float low, float high) {
    float value = values[get_global_id(0)];
    output[get_global_id(0)] = value < low ? low : value > high ? high : value;
}

__kernel void keep_inside(__global const float* gradient, __global const float* values, __global float* output, float low, float high) {
    float value = values[get_global_id(0)];
    output[get_global_id(0)] = value > low && value < high ? gradient[get_global_id(0)] : 0.0f;
}

__kernel void sum_middle(__global const float* values, __global float* output, int size, int inner) {
    int column = get_global_id(0), block = get_global_id(1);
    float sum = 0;
    for (int i = 0; i < size; i++) sum += values[((long) block * size + i) * inner + column];
    output[block * inner + column] = sum;
}

__kernel void max_pool(__global const float* images, __global float* values, __global int* positions, int height, int width, int top, int left, int stride, int kernelHeight, int kernelWidth) {
    int x = get_global_id(0), y = get_global_id(1), plane = get_global_id(2), firstRow = y * stride - top, firstColumn = x * stride - left;
    int start = plane * height * width, place = start + clamp(firstRow, 0, height - 1) * width + clamp(firstColumn, 0, width - 1);
    float best = -INFINITY;
    for (int row = max(firstRow, 0); row < min(firstRow + kernelHeight, height); row++) {
        for (int column = max(firstColumn, 0); column < min(firstColumn + kernelWidth, width); column++) {
            float value = images[start + row * width + column];
            if (value > best || isnan(value)) {
                best = value;
                place = start + row * width + column;
            }
        }
    }
    int target = (plane * get_global_size(1) + y) * get_global_size(0) + x;
    values[target] = best;
    positions[target] = place;
}

// Every input collects the gradients of the windows in which it was the largest value.
__kernel void max_pool_gradient(__global const float* gradient, __global const int* positions, __global float* output, int outputHeight, int outputWidth, int top, int left, int stride, int kernelHeight, int kernelWidth) {
    int x = get_global_id(0), y = get_global_id(1), plane = get_global_id(2), self = (plane * get_global_size(1) + y) * get_global_size(0) + x;
    float sum = 0;
    for (int row = max(0, (y + top - kernelHeight + stride) / stride); row <= min((y + top) / stride, outputHeight - 1); row++) {
        for (int column = max(0, (x + left - kernelWidth + stride) / stride); column <= min((x + left) / stride, outputWidth - 1); column++) {
            int window = (plane * outputHeight + row) * outputWidth + column;
            if (positions[window] == self) sum += gradient[window];
        }
    }
    output[self] = sum;
}

// Mean and squared distances of a part of a channel. The two steps keep them exact for values far from zero.
__kernel void channel_parts(__global const float* values, __global float* output, int run, int partLength) {
    int part = get_global_id(0), channel = get_global_id(1), first = part * partLength, count = min(partLength, run - first);
    __global const float* own = values + (long) channel * run + first;
    float sum = 0, squares = 0;
    for (int i = 0; i < count; i++) sum += own[i];
    float mean = sum / count;
    for (int i = 0; i < count; i++) squares += (own[i] - mean) * (own[i] - mean);
    vstore2((float2) (mean, squares), channel * get_global_size(0) + part, output);
}

__kernel void channel_products(__global const float* values, __global const float* gradient, __global const float* centers, __global float* output, int channels, int run, int partLength) {
    int part = get_global_id(0), channel = get_global_id(1), first = part * partLength, count = min(partLength, run - first);
    long start = (long) channel * run + first;
    float center = centers[channel % channels], sum = 0, products = 0;
    for (int i = 0; i < count; i++) {
        float own = gradient[start + i];
        sum += own;
        products += own * (values[start + i] - center);
    }
    vstore2((float2) (sum, products), channel * get_global_size(0) + part, output);
}

// The table holds center, factor, offset and slope of each channel.
__kernel void rescale(__global const float* values, __global const float* table, __global float* output, int channels) {
    long place = (long) get_global_id(1) * get_global_size(0) + get_global_id(0);
    float4 own = vload4(get_global_id(1) % channels, table);
    output[place] = (values[place] - own.x) * own.y + own.z;
}

__kernel void rescale_gradient(__global const float* values, __global const float* gradient, __global const float* table, __global float* output, int channels) {
    long place = (long) get_global_id(1) * get_global_size(0) + get_global_id(0);
    float4 own = vload4(get_global_id(1) % channels, table);
    output[place] = (gradient[place] + own.z - (values[place] - own.x) * own.w) * own.y;
}
__kernel void copy_blocks(__global const float* source, __global float* target, int sourceStart, int sourceStep, int targetStart, int targetStep) {
    long i = get_global_id(0), block = get_global_id(1);
    target[targetStart + block * targetStep + i] = source[sourceStart + block * sourceStep + i];
}

__kernel void adam(__global const float* weights, __global const float* gradient, __global const float* first, __global const float* second, __global float* newWeights, __global float* newFirst, __global float* newSecond,
                   float beta1, float beta2, float rest1, float rest2, float scale1, float scale2, float rate, float epsilon, float decay) {
    size_t i = get_global_id(0);
    float slope = gradient[i], weight = weights[i], average = rest1 * slope, square = rest2 * slope * slope;
    if (beta1 != 0) average += beta1 * first[i];
    if (beta2 != 0) square += beta2 * second[i];
    newFirst[i] = average;
    newSecond[i] = square;
    newWeights[i] = weight - rate * (scale1 * average / (sqrt(scale2 * square) + epsilon) + decay * weight);
}

#ifdef KW
// One filter for each channel. Places outside of the image count as zero.
__kernel void channel_convolve(__global const float* images, __global const float* weights, __global float* output, int channels, int height, int width, int outputHeight, int outputWidth, int top, int left, int batch) {
    int x = get_global_id(0), y = get_global_id(1), plane = get_global_id(2);
    __global const float* source = images + (long) plane * height * width;
    __global const float* own = weights + plane % channels * KH * KW;
    float sum = 0;
    for (int ky = 0; ky < KH; ky++) {
        int row = y * STRIDE + ky * DILATION - top;
        if (row < 0 || row >= height) continue;
        __attribute__((opencl_unroll_hint(KW)))
        for (int kx = 0; kx < KW; kx++) {
            int column = x * STRIDE + kx * DILATION - left;
            if (column >= 0 && column < width) sum = mad(own[ky * KW + kx], source[row * width + column], sum);
        }
    }
    output[((long) plane * outputHeight + y) * outputWidth + x] = sum;
}

__kernel void channel_input_gradient(__global const float* gradient, __global const float* weights, __global float* output, int channels, int height, int width, int outputHeight, int outputWidth, int top, int left, int batch) {
    int x = get_global_id(0), y = get_global_id(1), plane = get_global_id(2);
    __global const float* source = gradient + (long) plane * outputHeight * outputWidth;
    __global const float* own = weights + plane % channels * KH * KW;
    float sum = 0;
    for (int ky = 0; ky < KH; ky++) {
        int row = y + top - ky * DILATION;
        if (row < 0 || row % STRIDE != 0 || row / STRIDE >= outputHeight) continue;
        __attribute__((opencl_unroll_hint(KW)))
        for (int kx = 0; kx < KW; kx++) {
            int column = x + left - kx * DILATION;
            if (column >= 0 && column % STRIDE == 0 && column / STRIDE < outputWidth) sum = mad(own[ky * KW + kx], source[row / STRIDE * outputWidth + column / STRIDE], sum);
        }
    }
    output[((long) plane * height + y) * width + x] = sum;
}

// One sum for each image, channel and weight.
__kernel void channel_weight_gradient(__global const float* images, __global const float* gradient, __global float* output, int channels, int height, int width, int outputHeight, int outputWidth, int top, int left, int batch) {
    int term = get_global_id(0), channel = get_global_id(1), image = get_global_id(2), plane = image * channels + channel, down = term / KW * DILATION - top, right = term % KW * DILATION - left;
    __global const float* source = images + (long) plane * height * width;
    __global const float* own = gradient + (long) plane * outputHeight * outputWidth;
    float sum = 0;
    for (int y = 0; y < outputHeight; y++) {
        int row = y * STRIDE + down;
        if (row < 0 || row >= height) continue;
        float line = 0;
        for (int x = 0; x < outputWidth; x++) {
            int column = x * STRIDE + right;
            if (column >= 0 && column < width) line = mad(source[row * width + column], own[y * outputWidth + x], line);
        }
        sum += line;
    }
    output[(long) plane * KH * KW + term] = sum;
}
#endif
