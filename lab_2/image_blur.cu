#include<cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include<filesystem>
using namespace std;

inline void cuda_check(cudaError_t e, const char* call, const char* file, int line)
{
    if (e != cudaSuccess)
    {
        fprintf(stderr, "CUDA error at %s:%d for %s: %s\n",
                file, line, call, cudaGetErrorString(e));
        exit(1);
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

__global__ void blur(const uint8_t* input, uint8_t* output, int width, int height, int R)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(col < width && row < height)
    {
        unsigned int count = 0;
        unsigned int sum = 0;
        for(int dx = -R ; dx <= R ; dx++)
        {
            for(int dy = -R; dy <= R ; dy++)
            {
                int x = col + dx;
                int y = row + dy;
                if(x >= 0 && x < width && y >= 0 && y < height)
                {
                    sum += input[y * width + x];
                    count++;
                }
            }
        }
        output[row * width + col] = sum / count;
    }
}

void blur_cpu(const uint8_t* input, uint8_t* output, int width, int height, int R)
{
    for(int row = 0 ; row < height ; row++)
    {
        for(int col = 0 ; col < width ; col++)
        {
            unsigned int count = 0;
            unsigned int sum = 0;
            for(int dx = -R ; dx <= R ; dx++)
            {
                for(int dy = -R; dy <= R ; dy++)
                {
                    int x = col + dx;
                    int y = row + dy;
                    if(x >= 0 && x < width && y >= 0 && y < height)
                    {   
                        sum += input[y * width + x];
                        count++;
                    }
                }
            }
            output[row * width + col] = sum / count;
        }
    }
}

bool verify(const uint8_t* got, const uint8_t* ref, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        if (got[i] != ref[i])
        {
            cerr << "Mismatch at index " << i << ": got=" << int(got[i])
                 << " ref=" << int(ref[i])
                 << " error=" << abs(int(got[i]) - int(ref[i])) << '\n';
            return false;
        }
    }
    return true;
}

struct Image
{
    int w, h;
    vector<uint8_t> pixels;
};

Image load(const string& path) {
    ifstream file(path, ios::binary);

    string format;
    int width = 0, height = 0, maxval = 0;

    // Parse and validate the text header.
    if (!(file >> format >> width >> height >> maxval) ||
        format != "P5" || maxval != 255 ||
        width <= 0 || height <= 0) {
        throw runtime_error("Invalid PGM header: " + path);
    }

    // Consume exactly the converter's header newline.
    // All subsequent bytes are pixel values, even if they look like whitespace.
    char separator;
    if (!file.get(separator) || separator != '\n') {
        throw runtime_error("Expected newline after PGM header");
    }

    // Kernel indexing uses signed int.
    if (size_t(width) * height > size_t(numeric_limits<int>::max())) {
        throw runtime_error("Image is too large for kernel indexing: " + path);
    }

    // Promote before multiplication; each grayscale pixel occupies one byte.
    Image image{
        width,
        height,
        vector<uint8_t>(size_t(width) * height)
    };

    // Read the binary pixels into host memory.
    if (!file.read(
            reinterpret_cast<char*>(image.pixels.data()),
            static_cast<streamsize>(image.pixels.size()))) {
        throw runtime_error("Incomplete pixel data: " + path);
    }

    return image;
}

void save(const string& path, int width, int height,
          const vector<uint8_t>& pixels)
{
    if (width <= 0 || height <= 0 ||
        pixels.size() != size_t(width) * height)
    {
        throw runtime_error("Invalid output dimensions or buffer");
    }

    ofstream file(path, ios::binary);

    // Write the text header followed immediately by the binary pixels.
    file << "P5\n" << width << ' ' << height << "\n255\n";
    file.write(
    reinterpret_cast<const char*>(pixels.data()),
    static_cast<streamsize>(pixels.size()));

    file.close();
    if (!file)
    {
        throw runtime_error("Cannot write image: " + path);
    }
}

int main(int argc, char** argv)
{
    try
    {
        int R = 1;
        int block_x = 8, block_y = 8;
        string input_file, output_file;
        auto integer = [](const string& value) {
            size_t consumed = 0;
            int result = stoi(value, &consumed);
            if (consumed != value.size()) throw runtime_error("Invalid integer: " + value);
            return result;
        };
        for (int i = 1; i < argc; i += 2)
        {
            string arg = argv[i];
            if (i + 1 >= argc) throw runtime_error("Missing value for " + arg);
            if (arg == "--R")
            {
                R = integer(argv[i + 1]);
            }
            else if (arg == "--block_x")
            {
                block_x = integer(argv[i + 1]);
            }
            else if (arg == "--block_y")
            {
                block_y = integer(argv[i + 1]);
            }
            else if (arg == "--input")
            {
                input_file = argv[i + 1];
            }
            else if (arg == "--output")
            {
                output_file = argv[i + 1];
            }
            else throw runtime_error("Unknown option: " + arg);
        }

        if (input_file.empty())
        {
            cerr << "Usage: " << argv[0]
                 << " --input image.pgm [--output result.pgm --R 1 --block_x 8 --block_y 8]\n";
            return 1;
        }

        // Retain the conservative radius limit; sums also fit unsigned int.
        if (R < 0 || R > 1450) throw runtime_error("Radius must be in [0, 1450]");
        if (block_x <= 0 || block_y <= 0 || block_x > 1024 || block_y > 1024 ||
            static_cast<long long>(block_x) * block_y > 1024)
            throw runtime_error("Invalid CUDA block dimensions");

        Image image = load(input_file);
        int width = image.w, height = image.h;
        vector<uint8_t>& input = image.pixels;
        filesystem::path path(input_file);
        if (output_file.empty())
            output_file = (path.parent_path() / (path.stem().string() + "_output.pgm")).string();
        if (filesystem::exists(output_file) && filesystem::equivalent(path, output_file))
            throw runtime_error("Output must differ from input");
        const size_t bytes = image.pixels.size();
        vector<uint8_t> output(bytes), ref(bytes);
        blur_cpu(input.data(), ref.data(), width, height, R);

        dim3 block(block_x, block_y);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
        uint8_t *d_input, *d_output;
        CUDA_CHECK(cudaMalloc(&d_input, bytes));
        CUDA_CHECK(cudaMalloc(&d_output, bytes));
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));
        // Every valid output pixel is written by the kernel; no output upload is needed.

        // Establish correctness before collecting performance measurements.
        blur<<<grid, block>>>(d_input, d_output, width, height, R);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
        if (!verify(output.data(), ref.data(), bytes))
        {
            CUDA_CHECK(cudaFree(d_input));
            CUDA_CHECK(cudaFree(d_output));
            return 1;
        }

        const int warmupRuns = 10;
        const int measuredRuns = 31;
        for (int i = 0; i < warmupRuns; ++i)
        {
            blur_cpu(input.data(), ref.data(), width, height, R);
        }
        vector<double> cpu_times(measuredRuns);
        for (int i = 0; i < measuredRuns; ++i)
        {
            auto cpu_start = chrono::steady_clock::now();
            blur_cpu(input.data(), ref.data(), width, height, R);
            auto cpu_stop = chrono::steady_clock::now();
            cpu_times[i] = chrono::duration<double, milli>(cpu_stop - cpu_start).count();
            // Use every result outside the timed region.
            if (!verify(output.data(), ref.data(), bytes)) return 1;
        }
        sort(cpu_times.begin(), cpu_times.end());
        double cpu_median_ms = cpu_times[measuredRuns / 2];

        for (int i = 0; i < warmupRuns; ++i)
        {
            blur<<<grid, block>>>(d_input, d_output, width, height, R);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        vector<float> kernel_times(measuredRuns);
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        for (int i = 0; i < measuredRuns; ++i)
        {
            CUDA_CHECK(cudaEventRecord(start));
            blur<<<grid, block>>>(d_input, d_output, width, height, R);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&kernel_times[i], start, stop));
        }
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        sort(kernel_times.begin(), kernel_times.end());
        float median_ms = kernel_times[measuredRuns / 2];
        CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));

        bool pass = verify(output.data(), ref.data(), bytes);
        cout << (pass ? "PASS" : "FAIL") << " width=" << width << " height=" << height
             << " R=" << R << " block=(" << block_x << ',' << block_y << ")\n";
        cout << "Pixel bytes uploaded: " << bytes << " Grid=(" << grid.x << ',' << grid.y << ")\n";
        cout << "Warm-ups: " << warmupRuns << " Repetitions: " << measuredRuns << '\n';
        cout << fixed << setprecision(6);
        cout << "Median CPU time: " << cpu_median_ms << " ms\n";
        cout << "Median GPU kernel time: " << median_ms << " ms\n";
        cout << "CPU/GPU speedup: " << cpu_median_ms / median_ms << "x\n";
        if (!pass)
        {
            return 1;
        }
        save(output_file, width, height, output);
        cout << "Blurred image saved to: " << output_file << "\n\n";
        return 0;
    }
    catch (const exception& error)
    {
        cerr << error.what() << '\n';
        return 1;
    }
}
