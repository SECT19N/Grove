// The driver compiles this text once for each set of options, and only the part that belongs to them, so that it stays quick.
// Convolution and matrix kernels use Intel sub-groups: 16 work items run together, and in most kernels each one handles one output channel.
#ifdef SUBGROUPS
#define READ(p) as_float(intel_sub_group_block_read((const __global uint*)(p)))
#define SUBGROUP __attribute__((intel_reqd_sub_group_size(16)))
#endif

#if defined PAIR
// PAIR is a formula with a and b. Either of them may be a single number instead of an array.
#ifdef FIRST_NUMBER
#define FIRST float a
#define GET_FIRST(place)
#else
#define FIRST __global const float* first
#define GET_FIRST(place) float a = first[place];
#endif
#ifdef SECOND_NUMBER
#define SECOND float b
#define GET_SECOND(place)
#else
#define SECOND __global const float* second
#define GET_SECOND(place) float b = second[place];
#endif

__kernel void pair(FIRST, SECOND, __global float* output, int a0, int a1, int a2, int a3, int b0, int b1, int b2, int b3, int size1) {
    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2) % size1, w = get_global_id(2) / size1;
    GET_FIRST(w * a0 + z * a1 + y * a2 + x * a3)
    GET_SECOND(w * b0 + z * b1 + y * b2 + x * b3)
    output[(get_global_id(2) * get_global_size(1) + y) * get_global_size(0) + x] = PAIR;
}

// Six dimensions. The work items go through the last two, and through the first four together.
__kernel void pair_deep(FIRST, SECOND, __global float* output, int a0, int a1, int a2, int a3, int a4, int a5, int b0, int b1, int b2, int b3, int b4, int b5, int size1, int size2, int size3) {
    int x = get_global_id(0), y = get_global_id(1), rest = get_global_id(2), i3 = rest % size3, i2 = rest / size3 % size2, i1 = rest / size3 / size2 % size1, i0 = rest / size3 / size2 / size1;
    GET_FIRST(i0 * a0 + i1 * a1 + i2 * a2 + i3 * a3 + y * a4 + x * a5)
    GET_SECOND(i0 * b0 + i1 * b1 + i2 * b2 + i3 * b3 + y * b4 + x * b5)
    output[((long) rest * get_global_size(1) + y) * get_global_size(0) + x] = PAIR;
}

#elif defined APPLY
// The last step of norms and softmax. APPLY is a formula with a, b and the two numbers that own and other hold for each row.
__kernel void apply_rows(__global const float* first, __global const float* second, __global const float* table, __global const float* others, __global float* output) {
    long place = (long) get_global_id(1) * get_global_size(0) + get_global_id(0);
    float a = first[place], b = second[place];
    float2 own = vload2(get_global_id(1), table), other = vload2(get_global_id(1), others);
    output[place] = APPLY;
}

#elif defined ROWS
// Sums over parts of long rows. With WIDE, 16 work items share a part and read neighbouring numbers.
#ifdef WIDE
#define PART_KERNEL SUBGROUP __kernel
#define PART get_group_id(0)
#define PARTS get_num_groups(0)
#define STEP 16
#define LANE get_sub_group_local_id()
#define NEXT(p) READ(p)
#define ALL(x) sub_group_reduce_add(x)
#define MOST(x) sub_group_reduce_max(x)
#else
#define PART_KERNEL __kernel
#define PART get_global_id(0)
#define PARTS get_global_size(0)
#define STEP 1
#define LANE 0
#define NEXT(p) (*(p))
#define ALL(x) (x)
#define MOST(x) (x)
#endif

// Mean and squared distances of a part of a channel. The two steps keep them exact for values far from zero.
PART_KERNEL void channel_parts(__global const float* values, __global float* output, int run, int partLength) {
    int part = PART, channel = get_global_id(1), first = part * partLength, count = min(partLength, run - first), lane = LANE;
    __global const float* own = values + (long) channel * run + first;
    float sum = 0, squares = 0;
    for (int i = 0; i < count; i += STEP) {
        float value = NEXT(own + i);
        if (i + lane < count) sum += value;
    }
    float mean = ALL(sum) / count;
    for (int i = 0; i < count; i += STEP) {
        float distance = NEXT(own + i) - mean;
        if (i + lane < count) squares += distance * distance;
    }
    squares = ALL(squares);
    if (lane == 0) vstore2((float2) (mean, squares), channel * PARTS + part, output);
}

PART_KERNEL void channel_products(__global const float* values, __global const float* gradient, __global const float* centers, __global float* output, int channels, int run, int partLength) {
    int part = PART, channel = get_global_id(1), first = part * partLength, count = min(partLength, run - first), lane = LANE;
    long start = (long) channel * run + first;
    float center = centers[2 * (channel % channels)], sum = 0, products = 0;
    for (int i = 0; i < count; i += STEP) {
        float own = NEXT(gradient + start + i), value = NEXT(values + start + i);
        if (i + lane < count) {
            sum += own;
            products += own * (value - center);
        }
    }
    sum = ALL(sum);
    products = ALL(products);
    if (lane == 0) vstore2((float2) (sum, products), channel * PARTS + part, output);
}

// Largest score of a part, and the sum of the powers of e below it.
PART_KERNEL void score_parts(__global const float* values, __global float* output, int run, int partLength) {
    int part = PART, row = get_global_id(1), first = part * partLength, count = min(partLength, run - first), lane = LANE;
    __global const float* own = values + (long) row * run + first;
    float most = -INFINITY, sum = 0;
    for (int i = 0; i < count; i += STEP) {
        float value = NEXT(own + i);
        if (i + lane < count && value > most) most = value;
    }
    most = MOST(most);
    for (int i = 0; i < count && most != -INFINITY; i += STEP) {
        float value = NEXT(own + i);
        if (i + lane < count) sum += exp(value - most);
    }
    sum = ALL(sum);
    if (lane == 0) vstore2((float2) (most, sum), row * PARTS + part, output);
}

#elif defined BITS
#ifdef SUBGROUPS
// Packed weights. Each lane is one output. Four inputs of 16 outputs lie together, and so do two such steps if the codes have 4 bits.
#if BITS == 8
#define PREPARE(table)
inline float4 codes_at(__global const uint* codes, long step) {
    return convert_float4(as_char4(intel_sub_group_block_read(codes + step * 16)));
}
#define CODES(step) codes_at(codes, step)
#else
#define PREPARE(table) float value = READ(table)
inline float4 codes_at(__global const uint* codes, long step, float value) {
    uint lane = get_sub_group_local_id(), pairs = intel_sub_group_block_read(codes + step * 8);
    uchar4 own = as_uchar4(intel_sub_group_shuffle(pairs, lane & 7) >> (lane < 8 ? 0 : 4) & 0x0F0F0F0Fu);
    return (float4) (intel_sub_group_shuffle(value, own.x), intel_sub_group_shuffle(value, own.y), intel_sub_group_shuffle(value, own.z), intel_sub_group_shuffle(value, own.w));
}
#define CODES(step) codes_at(codes, step, value)
#endif

// scaleSteps: after how many steps a new scale begins. There are scaleBlocks of them in each group of outputs.
SUBGROUP __kernel void multiply_packed(__global const float* left, __global const uint* codes, __global const float* scales, __global const float* table, __global float* output, int inner, int steps, int rows, int width, int scaleSteps, int scaleBlocks) {
    int group = get_group_id(0), top = get_global_id(1) * 8, column = group * 16 + get_sub_group_local_id();
    PREPARE(table);
    float sums[8];
    for (int i = 0; i < 8; i++) sums[i] = 0;
    for (int k = 0; k < steps; k += 4) {
        float own[8], scale = READ(scales + ((long) group * scaleBlocks + k / scaleSteps) * 16);
        __attribute__((opencl_unroll_hint(8)))
        for (int i = 0; i < 8; i++) own[i] = READ(left + (long) (top + i) * inner + 4 * k);
        __attribute__((opencl_unroll_hint(4)))
        for (int q = 0; q < 4; q++) {
            float4 code = scale * CODES((long) group * steps + k + q);
            __attribute__((opencl_unroll_hint(8)))
            for (int i = 0; i < 8; i++) {
                float sum = mad(code.x, intel_sub_group_shuffle(own[i], 4 * q), sums[i]);
                sum = mad(code.y, intel_sub_group_shuffle(own[i], 4 * q + 1), sum);
                sum = mad(code.z, intel_sub_group_shuffle(own[i], 4 * q + 2), sum);
                sums[i] = mad(code.w, intel_sub_group_shuffle(own[i], 4 * q + 3), sum);
            }
        }
    }
    if (column < width) {
        for (int i = 0; i < 8 && top + i < rows; i++) output[(long) (top + i) * width + column] = sums[i];
    }
}

// The way back: every group of outputs adds to the same four inputs.
SUBGROUP __kernel void multiply_packed_back(__global const float* gradient, __global const uint* codes, __global const float* scales, __global const float* table, __global float* output, int wide, int steps, int rows, int width, int scaleSteps, int scaleBlocks) {
    int step = get_group_id(0), top = get_global_id(1) * 8;
    PREPARE(table);
    float4 sums[8];
    for (int i = 0; i < 8; i++) sums[i] = 0;
    for (int group = 0; group < wide / 16; group++) {
        float4 code = READ(scales + ((long) group * scaleBlocks + step / scaleSteps) * 16) * CODES((long) group * steps + step);
        __attribute__((opencl_unroll_hint(8)))
        for (int i = 0; i < 8; i++) sums[i] = mad(code, (float4) READ(gradient + (long) (top + i) * wide + group * 16), sums[i]);
    }
    for (int i = 0; i < 8; i++) {
        float total[4] = { sub_group_reduce_add(sums[i].x), sub_group_reduce_add(sums[i].y), sub_group_reduce_add(sums[i].z), sub_group_reduce_add(sums[i].w) };
        if (get_sub_group_local_id() == 0 && top + i < rows) {
            for (int j = 0; j < 4 && 4 * step + j < width; j++) output[(long) (top + i) * width + 4 * step + j] = total[j];
        }
    }
}
#endif

#elif defined KW
#ifdef SUBGROUPS
// POSITIONS outputs of one row are computed together from 16 neighbouring inputs. Each group of channels counts as an image of its own.
SUBGROUP __kernel void convolve(__global const float* images, __global const float* weights, __global float* output, int channels, int frameHeight, int frameWidth, int filters, int height, int width, int groups) {
    int block = get_group_id(0), left = get_global_id(1) * POSITIONS, row = get_global_id(2), image = row / height, y = row % height;
    __global const float* source = images + (long) image * channels * frameHeight * frameWidth;
    __global const float* own = weights + (long) (image % groups * get_num_groups(0) + block) * channels * KH * KW * 16;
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

#ifdef SUBGROUPS
// The same for 16 neighbours at once, which share their weights and most of what they read. The images lie in frames, so that no place is outside.
#if STRIDE == 1
#define LINES(p) float near = READ(p), far = READ((p) + 16)
#define AT(p, kx) intel_sub_group_shuffle_down(near, far, (uint) ((kx) * DILATION))
#else
#define LINES(p)
#define AT(p, kx) every_second(READ((p) + (kx) * DILATION), READ((p) + (kx) * DILATION + 16))
inline float every_second(float near, float far) {
    uint lane = get_sub_group_local_id(), place = 2 * lane & 15;
    float first = intel_sub_group_shuffle(near, place), second = intel_sub_group_shuffle(far, place);
    return lane < 8 ? first : second;
}
#endif

#ifdef MIRRORED
#define TERM(ky, kx) (KH * KW - 1 - (ky) * KW - (kx))
#else
#define TERM(ky, kx) ((ky) * KW + (kx))
#endif

SUBGROUP __kernel void channel_convolve_wide(__global const float* images, __global const float* weights, __global float* output, int channels, int frameHeight, int frameWidth, int height, int width) {
    int left = get_group_id(0) * 16, y = get_global_id(1), plane = get_global_id(2), column = left + get_sub_group_local_id();
    __global const float* source = images + ((long) plane * frameHeight + y * STRIDE) * frameWidth + left * STRIDE;
    __global const float* own = weights + plane % channels * KH * KW;
    float sum = 0, weights1 = READ(own);
#if KH * KW > 16
    float weights2 = READ(own + 16);
#else
    float weights2 = 0;
#endif
    __attribute__((opencl_unroll_hint(KH)))
    for (int ky = 0; ky < KH; ky++) {
        __global const float* line = source + ky * DILATION * frameWidth;
        LINES(line);
        __attribute__((opencl_unroll_hint(KW)))
        for (int kx = 0; kx < KW; kx++) sum = mad(intel_sub_group_shuffle(TERM(ky, kx) < 16 ? weights1 : weights2, TERM(ky, kx) & 15), AT(line, kx), sum);
    }
    if (column < width) output[((long) plane * height + y) * width + column] = sum;
}

// One sum for each weight over some rows of one channel of an image.
SUBGROUP __kernel void channel_weight_gradient_wide(__global const float* images, __global const float* gradient, __global float* output, int frameHeight, int frameWidth, int height, int wide) {
    int plane = get_global_id(1), part = get_global_id(2), parts = get_global_size(2), planes = get_global_size(1);
    __global const float* source = images + (long) plane * frameHeight * frameWidth;
    __global const float* own = gradient + (long) plane * height * wide;
    float sums[KH * KW];
    for (int i = 0; i < KH * KW; i++) sums[i] = 0;
    for (int y = height * part / parts; y < height * (part + 1) / parts; y++) {
        for (int left = 0; left < wide; left += 16) {
            float value = READ(own + y * wide + left);
            __attribute__((opencl_unroll_hint(KH)))
            for (int ky = 0; ky < KH; ky++) {
                __global const float* line = source + (y * STRIDE + ky * DILATION) * frameWidth + left * STRIDE;
                LINES(line);
                __attribute__((opencl_unroll_hint(KW)))
                for (int kx = 0; kx < KW; kx++) sums[ky * KW + kx] = mad(value, AT(line, kx), sums[ky * KW + kx]);
            }
        }
    }
    for (int i = 0; i < KH * KW; i++) {
        float total = sub_group_reduce_add(sums[i]);
        if (get_sub_group_local_id() == 0) output[((long) part * planes + plane) * KH * KW + i] = total;
    }
}
#endif

#else
#ifdef SUBGROUPS
// Copies images into a frame of zeros. With spacing, zeros also go between the values.
__kernel void frame(__global const float* source, __global float* target, int height, int width, int top, int left, int spacing) {
    int x = (int) get_global_id(0) - left, y = (int) get_global_id(1) - top, plane = get_global_id(2);
    if (spacing == 1) {                                          // the usual case, without slow divisions
        target[(plane * get_global_size(1) + get_global_id(1)) * get_global_size(0) + get_global_id(0)] = x >= 0 && y >= 0 && x < width && y < height ? source[(plane * height + y) * width + x] : 0.0f;
        return;
    }
    bool inside = x >= 0 && y >= 0 && x % spacing == 0 && y % spacing == 0 && x / spacing < width && y / spacing < height;
    target[(plane * get_global_size(1) + get_global_id(1)) * get_global_size(0) + get_global_id(0)] = inside ? source[(plane * height + y / spacing) * width + x / spacing] : 0.0f;
}

// Weights [groups, filters, channels, terms] to [groups, filters / 16, channels, terms, 16]. Mirrored ones belong to the gradient of the input, which swaps filters and channels.
__kernel void arrange(__global const float* source, __global float* target, int filters, int channels, int terms, int mirrored) {
    int lane = get_global_id(0), term = get_global_id(1), row = get_global_id(2), rows = (filters + 15) / 16 * channels, own = row % rows, channel = own % channels, filter = own / channels * 16 + lane;
    source += (long) (row / rows) * filters * channels * terms;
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

// Matrices that are turned around on the way into their frame. Height and width are those of the result.
__kernel void frame_turned(__global const float* source, __global float* target, int height, int width) {
    int x = get_global_id(0), y = get_global_id(1), plane = get_global_id(2);
    target[((long) plane * get_global_size(1) + y) * get_global_size(0) + x] = x < width && y < height ? source[((long) plane * width + x) * height + y] : 0.0f;
}

// Matrices in frames whose sizes divide by 8 (rows) and 16 (inner and columns). With a step of 0, all products share one matrix.
SUBGROUP __kernel void multiply(__global const float* left, __global const float* right, __global float* output, int inner, int columns, int rows, int width, int leftStep, int rightStep) {
    int column = get_group_id(0) * 16, top = get_global_id(1) * 8, plane = get_global_id(2), lane = get_sub_group_local_id();
    left += (long) plane * leftStep * get_global_size(1) * 8 * inner;
    right += (long) plane * rightStep * inner * columns;
    output += (long) plane * rows * width;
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

// Batch norm: brings the sums over the parts of each channel in all images together. Factors are the mean and 1 / deviation.
__kernel void join_channels(__global const float* parts, __global float* factors, __global float* means, __global float* variances, int batch, int channels, int count, int run, int partLength, float epsilon) {
    int channel = get_global_id(0);
    float total = (float) batch * run, mean = 0, squares = 0;
    for (int image = 0; image < batch; image++) {
        __global const float* own = parts + ((long) image * channels + channel) * count * 2;
        for (int i = 0; i < count; i++) mean += own[2 * i] * (min(partLength, run - i * partLength) / total);
    }
    for (int image = 0; image < batch; image++) {
        __global const float* own = parts + ((long) image * channels + channel) * count * 2;
        for (int i = 0; i < count; i++) squares += own[2 * i + 1] + (own[2 * i] - mean) * (own[2 * i] - mean) * min(partLength, run - i * partLength);
    }
    means[channel] = mean;
    variances[channel] = squares / total;
    vstore2((float2) (mean, 1 / sqrt(squares / total + epsilon)), channel, factors);
}

// The sum of the gradient of each channel, and of its products with the distance from the mean. The second one times 1 / deviation is the gradient of the scale.
__kernel void join_channel_products(__global const float* parts, __global const float* factors, __global float* scaleGradient, __global float* shiftGradient, int batch, int channels, int count) {
    int channel = get_global_id(0);
    float2 sums = 0;
    for (int image = 0; image < batch; image++) {
        for (int i = 0; i < count; i++) sums += vload2(((long) image * channels + channel) * count + i, parts);
    }
    scaleGradient[channel] = sums.y * factors[2 * channel + 1];
    shiftGradient[channel] = sums.x;
}

__kernel void normalize_channels(__global const float* values, __global const float* factors, __global const float* scale, __global const float* shift, __global float* output, int channels) {
    long place = (long) get_global_id(1) * get_global_size(0) + get_global_id(0);
    int channel = get_global_id(1) % channels;
    output[place] = (values[place] - factors[2 * channel]) * (factors[2 * channel + 1] * scale[channel]) + shift[channel];
}

__kernel void normalize_channels_gradient(__global const float* values, __global const float* gradient, __global const float* factors, __global const float* scale, __global const float* scaleGradient, __global const float* shiftGradient, __global float* output, int channels, int total) {
    long place = (long) get_global_id(1) * get_global_size(0) + get_global_id(0);
    int channel = get_global_id(1) % channels;
    float own = factors[2 * channel + 1];
    output[place] = (gradient[place] - shiftGradient[channel] / total - (values[place] - factors[2 * channel]) * (scaleGradient[channel] / total * own)) * (scale[channel] * own);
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

__kernel void choose(__global const float* condition, __global const float* first, __global const float* second, __global float* output, int c0, int c1, int c2, int c3, int a0, int a1, int a2, int a3, int b0, int b1, int b2, int b3, int size1) {
    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2) % size1, w = get_global_id(2) / size1;
    output[(get_global_id(2) * get_global_size(1) + y) * get_global_size(0) + x] = condition[w * c0 + z * c1 + y * c2 + x * c3] != 0 ? first[w * a0 + z * a1 + y * a2 + x * a3] : second[w * b0 + z * b1 + y * b2 + x * b3];
}

// Brings the sums over the parts of each row together.
__kernel void join_parts(__global const float* parts, __global float* output, int count, int size, int partLength, int kind, float extra) {
    int row = get_global_id(0);
    parts += (long) row * count * 2;
    float2 result = 0;
    if (kind <= 1) {                                             // 0: mean and 1 / deviation. 1: 0 and 1 / root mean square
        float mean = 0, squares = 0;
        for (int i = 0; i < count && kind == 0; i++) mean += parts[2 * i] * min(partLength, size - i * partLength);
        mean /= size;
        for (int i = 0; i < count; i++) {
            float distance = parts[2 * i] - mean;
            squares += parts[2 * i + 1] + distance * distance * min(partLength, size - i * partLength);
        }
        result = (float2) (mean, 1 / sqrt(squares / size + extra));
    } else if (kind <= 3) {                                      // 2: largest score and 1 / sum. 3: largest score and logarithm of the sum
        float most = -INFINITY, sum = 0;
        for (int i = 0; i < count; i++) most = parts[2 * i] > most ? parts[2 * i] : most;
        for (int i = 0; i < count; i++) sum += parts[2 * i] == -INFINITY ? 0.0f : parts[2 * i + 1] * exp(parts[2 * i] - most);
        result = (float2) (most, kind == 2 ? 1 / sum : log(sum));
    } else {                                                     // 4: both sums
        for (int i = 0; i < count; i++) result += vload2(i, parts);
        result *= extra;
    }
    vstore2(result, row, output);
}

// Adds up every part of the middle dimension. Few long sums become many short ones, which keeps the chip busy and the rounding small.
__kernel void sum_parts(__global const float* values, __global float* output, int size, int inner, int partLength) {
    int column = get_global_id(0), part = get_global_id(1), block = get_global_id(2);
    float sum = 0;
    for (int i = part * partLength; i < min((part + 1) * partLength, size); i++) sum += values[((long) block * size + i) * inner + column];
    output[(block * get_global_size(1) + part) * inner + column] = sum;
}

// Values at chosen places of the middle dimension.
__kernel void pick(__global const float* source, __global const int* places, __global float* output, int size) {
    long column = get_global_id(0), i = get_global_id(1), block = get_global_id(2), inner = get_global_size(0);
    output[(block * get_global_size(1) + i) * inner + column] = source[(block * size + places[i]) * inner + column];
}

// The way back. Each place that was picked collects all of its gradients, so no two work items write to the same number.
__kernel void add_picked(__global const float* gradient, __global float* target, __global const int* places, __global const int* starts, __global const int* sources, int size, int count) {
    long column = get_global_id(0), i = get_global_id(1), block = get_global_id(2), inner = get_global_size(0);
    float sum = 0;
    for (int j = starts[i]; j < starts[i + 1]; j++) sum += gradient[(block * count + sources[j]) * inner + column];
    target[(block * size + places[i]) * inner + column] += sum;
}

__kernel void clear(__global float* target) {
    target[get_global_id(0)] = 0;
}

__kernel void add_blocks(__global const float* source, __global float* target, int targetStart, int targetStep) {
    long i = get_global_id(0), block = get_global_id(1);
    target[targetStart + block * targetStep + i] += source[block * get_global_size(0) + i];
}

// Largest or smallest value of each line and where it was. The first one wins, and a value that is not a number ends the search.
__kernel void extreme(__global const float* values, __global float* output, __global float* positions, int size, int largest) {
    long column = get_global_id(0), block = get_global_id(1), inner = get_global_size(0), start = block * size * inner + column;
    float best = values[start];
    int place = 0;
    for (int i = 1; i < size && !isnan(best); i++) {
        float value = values[start + i * inner];
        if ((largest ? value > best : value < best) || isnan(value)) {
            best = value;
            place = i;
        }
    }
    output[block * inner + column] = best;
    positions[block * inner + column] = place;
}

__kernel void extreme_gradient(__global const float* gradient, __global const float* positions, __global float* output) {
    long column = get_global_id(0), i = get_global_id(1), block = get_global_id(2), inner = get_global_size(0), line = block * inner + column;
    output[(block * get_global_size(1) + i) * inner + column] = positions[line] == i ? gradient[line] : 0.0f;
}

// Weight updates with one running value per weight. The kinds are those of UpdateKind.
__kernel void update(__global const float* weights, __global const float* gradient, __global const float* state, __global float* newWeights, __global float* newState, int kind, int isFirst, float rate, float first, float second, float third) {
    size_t i = get_global_id(0);
    float weight = weights[i], slope = gradient[i], old = isFirst ? 0.0f : state[i], next = 0, change = 0;
    switch (kind) {
        case 0: next = isFirst ? slope : first * old + slope; change = next; break;
        case 1: next = isFirst ? slope : first * old + slope; change = slope + first * next; break;
        case 2: next = old + slope * slope; change = slope / (sqrt(next) + first); break;
        case 3: next = first * old + (1 - first) * slope * slope; change = slope / (sqrt(next) + second); break;
        case 4: {
            float direction = first * old + (1 - first) * slope;
            change = (direction > 0 ? 1.0f : direction < 0 ? -1.0f : 0.0f) + third * weight;
            next = second * old + (1 - second) * slope;
            break;
        }
    }
    newState[i] = next;
    newWeights[i] = weight - rate * change;
}
#endif
